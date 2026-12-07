import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yaml

# PAGE CONFIG — MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="ECMWF Ensemble Fog Forecast",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_CITIES = {
    "Amritsar": [31.634, 74.872],
    "Mumbai": [19.076, 72.878],
    "Delhi": [28.614, 77.209],
    "Gurugram": [28.459, 77.027],
    "Bengaluru": [12.972, 77.595],
    "Chennai": [13.083, 80.271],
    "Kolkata": [22.573, 88.364],
    "Custom Location": None,
}

REPORT_REGIONS = {
    "Jammu": (32.7266, 74.8570),
    "Amritsar": (31.6340, 74.8723),
    "Jalandhar": (31.3260, 75.5762),
    "Dehradun": (30.3165, 78.0322),
    "Ludhiana": (30.9010, 75.8573),
    "Chandigarh": (30.7333, 76.7794),
    "Kanpur": (26.4499, 80.3319),
    "Delhi NCR": (28.6139, 77.2090),
    "Bhopal": (23.2599, 77.4126),
    "Pune": (18.5204, 73.8567),
    "Lucknow": (26.8467, 80.9462),
    "Agra": (27.1767, 78.0081),
    "Jaipur": (26.9124, 75.7873),
}

FOG_SEVERITY_RANK = {
    "No FOG": 0,
    "Shallow Fog": 1,
    "Moderate Fog": 2,
    "Dense Fog": 3,
    "Very Dense Fog": 4,
}

# 10-Year Amritsar Climatology Benchmarks (Sections 4, 5, 6)
AMRITSAR_CLIMO = {
    "pre_morning_utc_hours": (18, 19, 20, 21),
    "pre_morning_rh": 95.0,
    "pre_morning_spread": 0.8,
    "pre_morning_pressure": 1018.1,
    "dense_spread": 0.4,
    "dense_rh": 97.0,
    "dense_wind": 2.06,
    "very_dense_wind": 1.56,
    "ridge_pressure": 1018.0,
    "fullday_t_median": 9.8,
}


@st.cache_data
def load_config(config_path: str = "config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r") as file:
            data = yaml.safe_load(file) or {}
        if "major_cities" in data and isinstance(data["major_cities"], dict):
            data["major_cities"].setdefault("Amritsar", [31.634, 74.872])
            data["major_cities"].setdefault("Custom Location", None)
            return data
    return {"major_cities": DEFAULT_CITIES}


CONFIG = load_config()
MAJOR_CITIES = CONFIG["major_cities"]

valid_initial_cities = [city for city, coords in MAJOR_CITIES.items() if coords]
first_city = "Amritsar" if "Amritsar" in valid_initial_cities else valid_initial_cities[0]
default_lat, default_lon = MAJOR_CITIES.get(first_city, [31.634, 74.872])

if "lat" not in st.session_state:
    st.session_state.lat = float(default_lat)
if "lon" not in st.session_state:
    st.session_state.lon = float(default_lon)


def is_amritsar_node(lat: float, lon: float, city_label: str) -> bool:
    if city_label == "Amritsar":
        return True
    return abs(lat - 31.634) <= 0.15 and abs(lon - 74.872) <= 0.15


def find_matched_city(lat: float, lon: float) -> str:
    for city, coords in MAJOR_CITIES.items():
        if coords and round(coords[0], 3) == round(lat, 3) and round(coords[1], 3) == round(lon, 3):
            return city
    return "Custom Location"


def degrees_to_cardinal(deg: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int((deg + 11.25) / 22.5) % 16
    return dirs[idx]


def format_ordinal_date(ts: pd.Timestamp) -> str:
    day = ts.day
    suffix = "th" if 11 <= (day % 100) <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix} {ts.strftime('%B')}"


@st.cache_data(show_spinner=False)
def get_location_name(lat: float, lon: float, city_label: str) -> str:
    if city_label != "Custom Location":
        return city_label
    try:
        url = "https://nominatim.openstreetmap.org/reverse"
        response = requests.get(
            url,
            params={"lat": lat, "lon": lon, "format": "json", "zoom": 10},
            headers={"User-Agent": "FogForecastApp/1.0"},
            timeout=3,
        )
        data = response.json()
        if "display_name" in data:
            parts = data["display_name"].split(",")
            return f"{parts[0].strip()}, {parts[-1].strip()}"
    except Exception:
        pass
    return f"Custom Node ({lat:.3f}°N, {lon:.3f}°E)"


def get_member_cols(df: pd.DataFrame, variable: str) -> list:
    return sorted(
        col for col in df.columns
        if col == variable or col.startswith(f"{variable}_member")
    )


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ecmwf_ensemble_51(lat: float, lon: float, days: int = 10, model: str = "ecmwf_ifs025"):
    """Fetch ensemble forecast variables including Mean Sea Level Pressure & Wind Direction."""
    url = "https://ensemble-api.open-meteo.com/v1/ensemble"
    params = {
        "latitude": lat,
        "longitude": lon,
        "models": model,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "dew_point_2m",
            "precipitation",
            "cloud_cover",
            "pressure_msl",
        ],
        "forecast_days": days,
        "timezone": "auto",
    }

    required_variables = (
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "dew_point_2m",
        "precipitation",
        "cloud_cover",
        "pressure_msl",
    )
    last_error = "Unknown API error"

    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=(10, 60))
            data = response.json()

            if response.status_code != 200:
                last_error = data.get("reason", data.get("error", response.text))
            elif not isinstance(data.get("hourly"), dict):
                last_error = "Ensemble API response did not contain hourly data"
            else:
                df = pd.DataFrame(data["hourly"])
                if "time" not in df.columns:
                    last_error = "Ensemble API response did not contain time data"
                else:
                    missing = [
                        variable for variable in required_variables
                        if not get_member_cols(df, variable)
                    ]
                    if missing:
                        last_error = "Missing ensemble variables: " + ", ".join(missing)
                    else:
                        df["time"] = pd.to_datetime(df["time"], errors="coerce")
                        if df["time"].isna().any():
                            last_error = "Ensemble API returned invalid time values"
                        else:
                            # Also attach UTC timestamps for 18:00-21:00 UTC pre-morning checks
                            utc_offset_sec = data.get("utc_offset_seconds", 0)
                            df["time_utc"] = df["time"] - pd.to_timedelta(utc_offset_sec, unit="s")
                            return df, None
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)

        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))

    return None, last_error


@st.cache_data(ttl=1800, show_spinner="Fetching PBL height from ECMWF IFS...")
def fetch_ecmwf_ifs_pbl(lat: float, lon: float, days: int = 10):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "models": "ecmwf_ifs",
        "hourly": ["boundary_layer_height"],
        "forecast_days": days,
        "timezone": "auto",
    }
    FT_TO_METERS = 0.3048
    last_error = "Unknown API error"

    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=(20, 80))
            data = response.json()

            if response.status_code != 200:
                last_error = data.get("reason", data.get("error", response.text))
            elif not isinstance(data.get("hourly"), dict):
                last_error = "PBL API response did not contain hourly data"
            else:
                df = pd.DataFrame(data["hourly"])
                if "time" not in df.columns or "boundary_layer_height" not in df.columns:
                    last_error = "PBL API response did not contain time or boundary_layer_height"
                else:
                    df["time"] = pd.to_datetime(df["time"], errors="coerce")
                    unit = data.get("hourly_units", {}).get("boundary_layer_height", "m").lower()
                    if unit in ("ft", "feet"):
                        df["boundary_layer_height"] = df["boundary_layer_height"] * FT_TO_METERS
                    return df
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)

        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))

    st.warning(f"PBL height was unavailable after 3 attempts: {last_error}")
    return None


def compute_ensemble_visibility(df: pd.DataFrame) -> pd.DataFrame:
    t_cols = get_member_cols(df, "temperature_2m")
    td_cols = get_member_cols(df, "dew_point_2m")
    rh_cols = get_member_cols(df, "relative_humidity_2m")
    ws_cols = get_member_cols(df, "wind_speed_10m")
    pr_cols = get_member_cols(df, "precipitation")
    p_cols = get_member_cols(df, "pressure_msl")

    t_arr = df[t_cols].to_numpy(dtype=float)
    td_arr = df[td_cols].to_numpy(dtype=float)
    rh_arr = np.clip(df[rh_cols].to_numpy(dtype=float), 1.0, 100.0)
    ws_ms = df[ws_cols].to_numpy(dtype=float) / 3.6
    pr_arr = df[pr_cols].to_numpy(dtype=float)
    p_arr = df[p_cols].to_numpy(dtype=float)

    dp_spread = np.maximum(t_arr - td_arr, 0.0)
    vis_m = 6000.0 * np.exp(-0.085 * np.maximum(rh_arr - 70.0, 0.0)) * (1.0 + 1.4 * dp_spread)

    # High-pressure subsidence damping (>= 1018 hPa favors radiation fog persistence)
    pressure_factor = np.where(p_arr >= 1018.0, 0.88, 1.0)
    vis_m *= pressure_factor

    wind_factor = np.where(ws_ms > 2.5, 1.0 + 0.45 * (ws_ms - 2.5), 1.0)
    vis_m *= wind_factor

    rain_factor = np.where(pr_arr > 0.1, np.maximum(2500.0 / (1.0 + 0.3 * pr_arr), 1500.0), 0.0)
    vis_m = np.maximum(vis_m, rain_factor)
    vis_m = np.clip(vis_m, 50.0, 10000.0)

    vis_cols = [column.replace("temperature_2m", "visibility") for column in t_cols]
    return pd.DataFrame(vis_m, columns=vis_cols, index=df.index)


def classify_hourly_fog(rh: float, t: float, td: float, ws: float, pr: float, vis_m: float, p_msl: float = 1018.0) -> str:
    is_fog = (
        rh > 92.0
        and (t - td) <= 1.2
        and ws < 2.5
        and pr < 0.1
        and vis_m < 1000.0
    )
    if not is_fog:
        return "No FOG"
    if vis_m < 50.0 or (rh >= 98.0 and (t - td) <= 0.3 and ws <= 1.56 and p_msl >= 1018.0):
        return "Very Dense Fog"
    if vis_m < 200.0 or (rh >= 97.0 and (t - td) <= 0.4 and ws <= 2.06 and p_msl >= 1018.0):
        return "Dense Fog"
    if vis_m < 500.0 or (rh >= 95.0 and (t - td) <= 0.8):
        return "Moderate Fog"
    return "Shallow Fog"


def evaluate_amritsar_climatology(df, t_mean, td_mean, rh_mean, ws_mean, pr_mean, p_mean, wd_mean, v_mean):
    """Compute Amritsar-specific 10-year calibrated warning & precursor metrics."""
    spread = t_mean - td_mean

    # 1. Pre-Morning Trigger Window (18:00 - 21:00 UTC prior night)
    pre_mask = df["time_utc"].dt.hour.isin(AMRITSAR_CLIMO["pre_morning_utc_hours"])
    pre_df = df[pre_mask].copy()
    pre_df["rh"] = rh_mean[pre_mask]
    pre_df["spread"] = spread[pre_mask]
    pre_df["ws"] = ws_mean[pre_mask]
    pre_df["p_msl"] = p_mean[pre_mask]
    pre_df["wd"] = wd_mean[pre_mask]

    pre_trigger = (
        (pre_df["rh"] >= AMRITSAR_CLIMO["pre_morning_rh"])
        & (pre_df["spread"] <= AMRITSAR_CLIMO["pre_morning_spread"])
        & (pre_df["ws"] <= 1.0)
        & (pre_df["p_msl"] >= AMRITSAR_CLIMO["pre_morning_pressure"])
    )
    pre_trigger_nights = int(pre_df.loc[pre_trigger, "time_utc"].dt.date.nunique())

    # 2. Amritsar Category Classification (Section 6 thresholds)
    cats = [
        classify_hourly_fog(rh, t, td, ws, pr, v, p)
        for rh, t, td, ws, pr, v, p in zip(rh_mean, t_mean, td_mean, ws_mean, pr_mean, v_mean, p_mean)
    ]
    cat_series = pd.Series(cats, index=df.index)

    vd_hrs = int((cat_series == "Very Dense Fog").sum())
    d_hrs = int((cat_series == "Dense Fog").sum())
    m_hrs = int((cat_series == "Moderate Fog").sum())
    s_hrs = int((cat_series == "Shallow Fog").sum())

    # 3. Event Regime Match (Section 5: Full-Day vs Continuous Multi-Day vs Isolated)
    fog_mask = cat_series != "No FOG"
    daily_fog_hrs = fog_mask.groupby(df["time"].dt.date).sum()
    fog_days = int((daily_fog_hrs >= 2).sum())
    full_day_candidate = (
        (daily_fog_hrs >= 10).any()
        and (t_mean[fog_mask].median() <= 10.5 if fog_mask.any() else False)
        and (p_mean[fog_mask].median() >= 1018.2 if fog_mask.any() else False)
    )

    if full_day_candidate:
        expected_regime = "Full-Day Persistent Fog (T~9.8°C, P≥1018.5 hPa)"
    elif fog_days >= 2:
        expected_regime = f"Continuous Multi-Day Fog ({fog_days} days)"
    elif fog_days == 1:
        expected_regime = "Isolated Single-Day Fog"
    else:
        expected_regime = "No Fog Regime"

    # Dominant wind direction during highest risk hours
    ref_mask = fog_mask if fog_mask.any() else pre_mask
    dom_deg = float(wd_mean[ref_mask].median()) if ref_mask.any() else float(wd_mean.median())
    dom_dir = degrees_to_cardinal(dom_deg)
    favorable_wind = dom_dir in {"W", "WNW", "NW", "WSW"}

    # Render Amritsar Warning Banner
    st.markdown("### 🚨 Amritsar Calibrated Fog Warning (10-Year Climatology Engine)")
    if vd_hrs > 0 or d_hrs >= 2:
        st.error(
            f"🔴 **AMRITSAR HIGH-IMPACT FOG WARNING:** **{vd_hrs} hrs Very Dense** (<50 m) & "
            f"**{d_hrs} hrs Dense Fog** (<200 m) forecasted. Mean MSL Pressure: **{p_mean.mean():.1f} hPa** "
            f"(ridge threshold ≥1018.1 hPa), dominant wind **{dom_dir}** ({'favorable IGP trajectory' if favorable_wind else 'cross-flow'}). "
            f"Pre-morning 18–21 UTC trigger met on **{pre_trigger_nights} night(s)**."
        )
    elif m_hrs > 0 or pre_trigger_nights > 0:
        st.warning(
            f"🟠 **AMRITSAR MORNING FOG WATCH:** **{m_hrs} hrs Moderate** & **{s_hrs} hrs Shallow Fog** projected. "
            f"18:00–21:00 UTC pre-fog threshold (RH ≥95%, T–Td ≤0.8°C, P ≥1018.1 hPa) triggered on **{pre_trigger_nights} night(s)**."
        )
    else:
        st.success(
            f"🟢 **AMRITSAR LOW FOG RISK:** Sub-threshold conditions (Median T–Td: **{spread.median():.2f}°C**, "
            f"Mean Pressure: **{p_mean.mean():.1f} hPa**, Wind: **{dom_dir}**)."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Amritsar Event Regime", expected_regime.split(" (")[0])
    c2.metric("18–21 UTC Precursor Nights", f"{pre_trigger_nights} nights", "Target: RH≥95%, P≥1018.1")
    c3.metric("Dense / Very Dense Hrs", f"{d_hrs + vd_hrs} hrs", f"Mod: {m_hrs}h | Shal: {s_hrs}h")
    c4.metric("Mean MSLP & Wind Dir", f"{p_mean.mean():.1f} hPa", f"Dir: {dom_dir} ({dom_deg:.0f}°)")
    st.markdown("---")


def compute_daily_region_fog(region_name: str, lat: float, lon: float, days: int) -> dict:
    df, err = fetch_ecmwf_ensemble_51(lat, lon, days, "ecmwf_ifs025")
    if df is None or df.empty:
        return {"Region": region_name, "_error": err or "Unavailable"}

    t_mean = df[get_member_cols(df, "temperature_2m")].mean(axis=1)
    td_mean = df[get_member_cols(df, "dew_point_2m")].mean(axis=1)
    rh_mean = df[get_member_cols(df, "relative_humidity_2m")].mean(axis=1)
    ws_mean = (df[get_member_cols(df, "wind_speed_10m")] / 3.6).mean(axis=1)
    pr_mean = df[get_member_cols(df, "precipitation")].mean(axis=1)
    p_mean = df[get_member_cols(df, "pressure_msl")].mean(axis=1)
    v_mean = compute_ensemble_visibility(df).mean(axis=1)

    hourly_labels = [
        classify_hourly_fog(rh, t, td, ws, pr, v, p)
        for rh, t, td, ws, pr, v, p in zip(rh_mean, t_mean, td_mean, ws_mean, pr_mean, v_mean, p_mean)
    ]

    temp_df = pd.DataFrame({"date": df["time"].dt.normalize(), "label": hourly_labels})
    daily_status = {}
    for date_val, group in temp_df.groupby("date", sort=True):
        worst_label = max(group["label"], key=lambda x: FOG_SEVERITY_RANK[x])
        daily_status[pd.Timestamp(date_val)] = worst_label

    return {"Region": region_name, "daily": daily_status}


@st.cache_data(ttl=1800, show_spinner=False)
def generate_fog_pattern_excel(days: int = 7) -> bytes:
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(compute_daily_region_fog, region, coords[0], coords[1], days)
            for region, coords in REPORT_REGIONS.items()
        ]
        results = [future.result() for future in futures]

    all_dates = []
    for res in results:
        if "daily" in res and res["daily"]:
            all_dates = sorted(res["daily"].keys())[:days]
            break

    if not all_dates:
        start_date = pd.Timestamp.now().normalize()
        all_dates = [start_date + pd.Timedelta(days=i) for i in range(days)]

    week_num = all_dates[0].isocalendar().week
    title_text = f"Fog Pattern, Week {week_num} (Basis Monday)"
    date_headers = [format_ordinal_date(d) for d in all_dates]
    day_names = [d.strftime("%A") for d in all_dates]

    rows = []
    for idx, res in enumerate(results):
        row = {"Region": res["Region"]}
        for d, d_col, day_name in zip(all_dates, date_headers, day_names):
            if idx == 0:
                row[d_col] = day_name
            elif "daily" in res:
                row[d_col] = res["daily"].get(d, "No FOG")
            else:
                row[d_col] = "Data Unavailable"
        rows.append(row)

    report_df = pd.DataFrame(rows, columns=["Region"] + date_headers)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        report_df.to_excel(writer, index=False, startrow=1, sheet_name="Fog Pattern")
        ws = writer.sheets["Fog Pattern"]

        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

        ws.cell(row=1, column=1, value=title_text)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(date_headers) + 1)
        title_cell = ws.cell(row=1, column=1)
        title_cell.font = Font(bold=True, size=12, color="1F2937")
        title_cell.alignment = Alignment(horizontal="left", vertical="center")
        ws.row_dimensions[1].height = 24

        header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=10)
        day_fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
        day_font = Font(bold=True, color="1E293B", size=10)
        fog_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
        fog_font = Font(bold=True, color="991B1B", size=10)
        clear_font = Font(color="374151", size=10)
        thin_border = Border(
            left=Side(style="thin", color="CBD5E1"),
            right=Side(style="thin", color="CBD5E1"),
            top=Side(style="thin", color="CBD5E1"),
            bottom=Side(style="thin", color="CBD5E1"),
        )

        for col_idx in range(1, len(date_headers) + 2):
            cell = ws.cell(row=2, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border
        ws.row_dimensions[2].height = 22

        for r_idx in range(3, len(rows) + 3):
            ws.row_dimensions[r_idx].height = 20
            for c_idx in range(1, len(date_headers) + 2):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.border = thin_border
                val = str(cell.value or "")

                if c_idx == 1:
                    cell.font = Font(bold=True, color="111827", size=10)
                    cell.alignment = Alignment(horizontal="left", vertical="center")
                elif r_idx == 3:
                    cell.fill = day_fill
                    cell.font = day_font
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    if "Fog" in val and val != "No FOG":
                        cell.fill = fog_fill
                        cell.font = fog_font
                    else:
                        cell.font = clear_font

        ws.column_dimensions["A"].width = 16
        for c_idx in range(2, len(date_headers) + 2):
            col_letter = ws.cell(row=2, column=c_idx).column_letter
            ws.column_dimensions[col_letter].width = 16

    return output.getvalue()


# ================= SIDEBAR =================
st.sidebar.header("📍 Location Navigator")
city_names = list(MAJOR_CITIES.keys())
matched_city = find_matched_city(st.session_state.lat, st.session_state.lon)
default_idx = city_names.index(matched_city) if matched_city in city_names else city_names.index("Custom Location")

selected_city = st.sidebar.selectbox("🌆 Quick Select Station", city_names, index=default_idx)

if selected_city != matched_city and selected_city != "Custom Location":
    coords = MAJOR_CITIES[selected_city]
    if coords:
        st.session_state.lat = float(coords[0])
        st.session_state.lon = float(coords[1])
        st.rerun()

col1, col2 = st.sidebar.columns(2)
with col1:
    lat_input = st.number_input("Lat (°N)", -90.0, 90.0, st.session_state.lat, 0.001, format="%.3f")
with col2:
    lon_input = st.number_input("Lon (°E)", -180.0, 180.0, st.session_state.lon, 0.001, format="%.3f")

if lat_input != st.session_state.lat or lon_input != st.session_state.lon:
    st.session_state.lat = lat_input
    st.session_state.lon = lon_input
    st.rerun()

st.sidebar.markdown("---")
DAYS = st.sidebar.slider("Forecast Lookahead Horizon (Days)", 1, 10, 7)

st.sidebar.markdown("---")
st.sidebar.subheader("📥 Multi-City Fog Report")
if st.sidebar.button("Prepare All-Cities Fog Report", use_container_width=True):
    with st.sidebar.spinner("Compiling fog forecast for all 13 regions..."):
        st.session_state["fog_report_xlsx"] = generate_fog_pattern_excel(DAYS)
        st.session_state["fog_report_days"] = DAYS

if "fog_report_xlsx" in st.session_state:
    week_label = pd.Timestamp.now().isocalendar().week
    st.sidebar.download_button(
        label="⬇️ Download Fog Pattern (.xlsx)",
        data=st.session_state["fog_report_xlsx"],
        file_name=f"Fog_Pattern_Week_{week_label}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )


# ================= MAIN DASHBOARD =================
def render_fog_summary(times, t_mean, td_mean, rh_mean, ws_mean, pr_mean, p_mean, v_mean, df_pbl):
    is_fog = (
        (rh_mean > 95.0)
        & ((t_mean - td_mean) <= 0.8)
        & (ws_mean < 2.5)
        & (pr_mean < 0.1)
        & (v_mean < 1000.0)
    )

    if df_pbl is not None and not df_pbl.empty and "boundary_layer_height" in df_pbl.columns:
        pbl_aligned = df_pbl.set_index("time")["boundary_layer_height"].reindex(times).reset_index(drop=True)
        pbl_favorable = pbl_aligned.between(50.0, 300.0)
        is_dense = is_fog & (v_mean < 500.0) & pbl_favorable
    else:
        is_dense = is_fog & (v_mean < 500.0)

    is_mist = (~is_fog) & (rh_mean > 90.0) & (v_mean < 2000.0)
    fog_hours = int(is_fog.sum())
    dense_hours = int(is_dense.sum())
    mist_hours = int(is_mist.sum())
    min_vis = float(v_mean.min())

    if fog_hours:
        groups = (~is_fog).cumsum()
        longest_spell = int(is_fog.groupby(groups).sum().max())
        first_fog_time = times[is_fog].iloc[0].strftime("%b %d %H:%M")
        peak_idx = v_mean[is_fog].idxmin()
    else:
        longest_spell = 0
        first_fog_time = "—"
        peak_idx = v_mean.idxmin()
    peak_time = times.loc[peak_idx].strftime("%b %d %H:%M")

    if dense_hours >= 2:
        regime = "Dense / Deep Fog"
        st.error(
            f"🔴 **DENSE FOG ALERT ({dense_hours} hrs):** Minimum visibility **{min_vis:.0f} m** "
            f"around **{peak_time}**. Longest continuous fog spell: **{longest_spell} hrs** "
            f"(onset **{first_fog_time}**)."
        )
    elif fog_hours:
        regime = "Shallow / Ground Fog"
        st.warning(
            f"🟡 **SHALLOW FOG ADVISORY ({fog_hours} hrs):** Minimum visibility around "
            f"**{min_vis:.0f} m** (onset **{first_fog_time}**, max spell **{longest_spell} hrs**)."
        )
    elif mist_hours:
        regime = "Mist / Haze Only"
        st.info(
            f"🔵 **MIST / HAZE NOTICE ({mist_hours} hrs):** Minimum visibility "
            f"**{min_vis:.0f} m** around **{peak_time}**."
        )
    else:
        regime = "No Significant Fog"
        st.success(
            f"🟢 **CLEAR / LOW FOG RISK:** No sustained fog episodes detected. "
            f"Minimum ensemble mean visibility: **{min_vis:.0f} m**."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dominant Fog Regime", regime)
    m2.metric("Total Fog Hours (<1000 m)", f"{fog_hours} hrs", f"Max spell: {longest_spell} hrs")
    m3.metric("Dense Fog Hours (<500 m)", f"{dense_hours} hrs")
    m4.metric("Min Ensemble Visibility", f"{min_vis:.0f} m", f"MSLP: {p_mean.mean():.1f} hPa")
    st.markdown("---")


def style_ax(ax):
    ax.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors="white", which="both", labelsize=10)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.grid(True, color="white", alpha=0.1, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    for spine in ax.spines.values():
        spine.set_edgecolor("white")
        spine.set_alpha(0.3)


location_name = get_location_name(st.session_state.lat, st.session_state.lon, selected_city)
st.subheader(f"🌫️ Ensemble Fog Forecast — {location_name}")
st.caption(
    f"Coordinates: `{st.session_state.lat:.3f}°N, {st.session_state.lon:.3f}°E` | "
    "Fog conditions: RH >95%, T near dew point, wind <2.5 m/s, MSLP ≥1018 hPa, "
    "visibility <1000 m, and PBL height 50–300 m."
)

tab_ecmwf = st.tabs(["EU ECMWF_ENS"])[0]

with tab_ecmwf:
    with st.spinner(f"Aggregating ensemble members and generating forecast charts for {location_name}..."):
        df, api_err = fetch_ecmwf_ensemble_51(st.session_state.lat, st.session_state.lon, DAYS, "ecmwf_ifs025")
        df_pbl = fetch_ecmwf_ifs_pbl(st.session_state.lat, st.session_state.lon, DAYS)

        if df is None or df.empty:
            st.error(f"Unable to compile ECMWF IFS Ensemble timeline matrices: {api_err}")
        else:
            try:
                t_cols = get_member_cols(df, "temperature_2m")
                td_cols = get_member_cols(df, "dew_point_2m")
                rh_cols = get_member_cols(df, "relative_humidity_2m")
                pr_cols = get_member_cols(df, "precipitation")
                ws_cols = get_member_cols(df, "wind_speed_10m")
                wd_cols = get_member_cols(df, "wind_direction_10m")
                cc_cols = get_member_cols(df, "cloud_cover")
                p_cols = get_member_cols(df, "pressure_msl")

                t_mean = df[t_cols].mean(axis=1)
                t_p10 = df[t_cols].quantile(0.10, axis=1)
                t_p90 = df[t_cols].quantile(0.90, axis=1)
                td_mean = df[td_cols].mean(axis=1)

                rh_mean = df[rh_cols].mean(axis=1)
                rh_p10 = df[rh_cols].quantile(0.10, axis=1)
                rh_p90 = df[rh_cols].quantile(0.90, axis=1)

                pr_mean = df[pr_cols].mean(axis=1)

                ws_df = df[ws_cols] / 3.6
                ws_mean = ws_df.mean(axis=1)
                ws_p10 = ws_df.quantile(0.10, axis=1)
                ws_p90 = ws_df.quantile(0.90, axis=1)

                # Vector-averaged wind direction across ensemble members
                if wd_cols:
                    wd_rad = np.deg2rad(df[wd_cols].to_numpy(dtype=float))
                    wd_mean = pd.Series(
                        (np.rad2deg(np.arctan2(np.sin(wd_rad).mean(axis=1), np.cos(wd_rad).mean(axis=1))) + 360) % 360,
                        index=df.index,
                    )
                else:
                    wd_mean = pd.Series(270.0, index=df.index)

                p_mean = df[p_cols].mean(axis=1)
                p_p10 = df[p_cols].quantile(0.10, axis=1)
                p_p90 = df[p_cols].quantile(0.90, axis=1)

                cc_mean = df[cc_cols].mean(axis=1)
                cc_p10 = df[cc_cols].quantile(0.10, axis=1)
                cc_p90 = df[cc_cols].quantile(0.90, axis=1)

                vis_df = compute_ensemble_visibility(df)
                v_mean = vis_df.mean(axis=1)
                v_p10 = vis_df.quantile(0.10, axis=1)
                v_p90 = vis_df.quantile(0.90, axis=1)

                # Amritsar-Specific Warning Block (Computed exclusively for Amritsar)
                if is_amritsar_node(st.session_state.lat, st.session_state.lon, selected_city):
                    evaluate_amritsar_climatology(
                        df, t_mean, td_mean, rh_mean, ws_mean, pr_mean, p_mean, wd_mean, v_mean
                    )

                render_fog_summary(
                    df["time"], t_mean, td_mean, rh_mean, ws_mean, pr_mean, p_mean, v_mean, df_pbl
                )

                st.markdown("#### Mean Sea Level Pressure (MSLP)")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(df["time"], p_p10, p_p90, color="#ec4899", alpha=0.18, label="MSLP P10–P90")
                ax.plot(df["time"], p_mean, color="#ec4899", linewidth=2, label="Mean Pressure (hPa)")
                ax.axhline(1018.1, color="#10b981", linestyle="--", label="Amritsar Fog Ridge Threshold (1018.1 hPa)")
                ax.set_ylabel("Pressure (hPa)", weight="bold")
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Temperature & Dew Point")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(df["time"], t_p10, t_p90, color="#f97316", alpha=0.18, label="Temp P10–P90")
                ax.plot(df["time"], t_mean, color="#f97316", linewidth=2, label="Mean Temperature (°C)")
                ax.plot(df["time"], td_mean, color="#38bdf8", linewidth=1.5, linestyle=":", label="Mean Dew Point (°C)")
                ax.set_ylabel("Temperature (°C)", weight="bold")
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Relative Humidity")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(df["time"], rh_p10, rh_p90, color="#10b981", alpha=0.18, label="RH P10–P90")
                ax.plot(df["time"], rh_mean, color="#10b981", linewidth=2, label="Mean RH (%)")
                ax.axhline(95, color="#ef4444", linestyle="--", label="Fog Threshold (95%)")
                ax.set_ylabel("Relative Humidity (%)", weight="bold")
                ax.set_ylim(0, 105)
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Precipitation")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                for column in pr_cols:
                    ax.plot(df["time"], df[column], color="#60a5fa", linewidth=0.5, alpha=0.15)
                ax.bar(df["time"], pr_mean, color="#2563eb", width=0.03, label="Ensemble Mean Rain (mm)")
                ax.set_ylabel("Precipitation (mm)", weight="bold")
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Wind Velocity")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(df["time"], ws_p10, ws_p90, color="#eab308", alpha=0.18, label="Wind P10–P90")
                ax.plot(df["time"], ws_mean, color="#eab308", linewidth=2, label="Mean Wind (m/s)")
                ax.axhline(2.5, color="#ef4444", linestyle="--", label="Fog Maximum Wind (2.5 m/s)")
                ax.set_ylabel("Wind Velocity (m/s)", weight="bold")
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Total Cloud Cover")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(df["time"], cc_p10, cc_p90, color="#94a3b8", alpha=0.22, label="Cloud Cover P10–P90")
                ax.plot(df["time"], cc_mean, color="#e2e8f0", linewidth=2, label="Mean Cloud Cover (%)")
                ax.axhline(20, color="#10b981", linestyle="--", label="Clear-Sky Threshold (<20%)")
                ax.set_ylabel("Cloud Cover (%)", weight="bold")
                ax.set_ylim(0, 105)
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Visibility")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(df["time"], v_p10, v_p90, color="#38bdf8", alpha=0.18, label="Visibility P10–P90")
                ax.plot(df["time"], v_mean, color="#38bdf8", linewidth=2, label="Mean Visibility (m)")
                ax.axhspan(0, 1000, color="#ef4444", alpha=0.10, label="Fog Zone (<1000 m)")
                ax.axhline(1000, color="#ef4444", linestyle="--", label="Fog Threshold (1000 m)")
                ax.set_ylabel("Visibility (m)", weight="bold")
                ax.set_ylim(0, 10000)
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Planetary Boundary Layer (PBL) Height — ECMWF IFS")
                if df_pbl is not None and not df_pbl.empty and df_pbl["boundary_layer_height"].notna().any():
                    fig, ax = plt.subplots(figsize=(12, 4))
                    fig.patch.set_alpha(0)
                    style_ax(ax)
                    ax.plot(df_pbl["time"], df_pbl["boundary_layer_height"], color="#a855f7", linewidth=2, label="PBL Height (m)")
                    ax.axhspan(50, 300, color="#10b981", alpha=0.14, label="Favorable Fog PBL (50–300 m)")
                    ax.axhline(50, color="#10b981", linestyle="--")
                    ax.axhline(300, color="#10b981", linestyle="--")
                    ax.set_ylabel("PBL Height (m)", weight="bold")
                    ax.set_ylim(bottom=0)
                    ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                else:
                    st.info("PBL height data was not returned by ECMWF IFS for this location/horizon.")

            except Exception as plot_error:
                st.error(f"Failed to assemble ECMWF IFS Ensemble time-series charts: {plot_error}")