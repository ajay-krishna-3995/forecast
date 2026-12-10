import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

APP_DIR = Path(__file__).resolve().parent
MODEL_JSON_PATH = APP_DIR / "amritsar_fog_forecast_results.json"
AMRITSAR_COORDS = (31.6340, 74.8723)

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


@st.cache_resource
def load_ml_fog_artifact_from_bytes(raw_bytes: bytes):
    """Parses the trained 30-feature Logistic Regression JSON artifact."""
    payload = json.loads(raw_bytes.decode("utf-8"))
    artifact = payload.get("artifact", payload)
    threshold = float(
        payload.get("evaluation", {}).get(
            "optimal_threshold",
            payload.get("metadata", {}).get("optimal_threshold", 0.40),
        )
    )
    return artifact, threshold


def get_ml_fog_artifact(uploaded_file=None):
    """Loads the JSON model from sidebar upload or repo-relative paths."""
    if uploaded_file is not None:
        return (
            load_ml_fog_artifact_from_bytes(uploaded_file.getvalue()),
            uploaded_file.name,
        )

    candidate_paths = [
        MODEL_JSON_PATH,
        APP_DIR / "amritsar_fog_forecast_results_2.json",
        APP_DIR / "models" / "amritsar_fog_forecast_results.json",
        APP_DIR / "models" / "amritsar_fog_forecast_results_2.json",
        Path("amritsar_fog_forecast_results.json"),
        Path("amritsar_fog_forecast_results_2.json"),
    ]
    for path in candidate_paths:
        if path.exists():
            return load_ml_fog_artifact_from_bytes(path.read_bytes()), path.name

    return (None, 0.40), None


def is_amritsar_station(lat: float, lon: float, tol: float = 0.15) -> bool:
    return (
        abs(lat - AMRITSAR_COORDS[0]) <= tol
        and abs(lon - AMRITSAR_COORDS[1]) <= tol
    )


@st.cache_data
def load_config(config_path: Path = APP_DIR / "config.yaml") -> dict:
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if "major_cities" in data and isinstance(data["major_cities"], dict):
            data["major_cities"].setdefault("Custom Location", None)
            return data
    return {"major_cities": DEFAULT_CITIES}


CONFIG = load_config()
MAJOR_CITIES = CONFIG["major_cities"]

valid_initial_cities = [city for city, coords in MAJOR_CITIES.items() if coords]
first_city = (
    "Amritsar"
    if "Amritsar" in valid_initial_cities
    else (valid_initial_cities[0] if valid_initial_cities else "Mumbai")
)
default_lat, default_lon = MAJOR_CITIES.get(first_city, [31.634, 74.872])

if "lat" not in st.session_state:
    st.session_state.lat = float(default_lat)
if "lon" not in st.session_state:
    st.session_state.lon = float(default_lon)


def find_matched_city(lat: float, lon: float) -> str:
    for city, coords in MAJOR_CITIES.items():
        if (
            coords
            and round(coords[0], 3) == round(lat, 3)
            and round(coords[1], 3) == round(lon, 3)
        ):
            return city
    return "Custom Location"


def format_ordinal_date(ts: pd.Timestamp) -> str:
    day = ts.day
    if 11 <= (day % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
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
        col
        for col in df.columns
        if col == variable or col.startswith(f"{variable}_member")
    )


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ecmwf_ensemble_51(
    lat: float, lon: float, days: int = 10, model: str = "ecmwf_ifs025"
):
    """Fetch 51-member ECMWF ensemble variables including wind_direction_10m & pressure_msl."""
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
            "pressure_msl",
            "precipitation",
            "cloud_cover",
        ],
        "wind_speed_unit": "ms",
        "past_days": 1,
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
                        variable
                        for variable in required_variables
                        if not get_member_cols(df, variable)
                    ]
                    if missing:
                        last_error = "Missing ensemble variables: " + ", ".join(missing)
                    else:
                        df["time"] = pd.to_datetime(df["time"], errors="coerce")
                        if df["time"].isna().any():
                            last_error = "Ensemble API returned invalid time values"
                        else:
                            df = df.sort_values("time").reset_index(drop=True)
                            return df, None
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)

        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))

    return None, last_error


@st.cache_data(ttl=1800, show_spinner="Fetching PBL height from ECMWF IFS...")
def fetch_ecmwf_ifs_pbl(lat: float, lon: float, days: int = 10):
    """Fetch PBL separately. PBL failure must not prevent ensemble forecasts."""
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
                if (
                    "time" not in df.columns
                    or "boundary_layer_height" not in df.columns
                ):
                    last_error = "PBL API response did not contain time or boundary_layer_height"
                else:
                    df["time"] = pd.to_datetime(df["time"], errors="coerce")
                    unit = (
                        data.get("hourly_units", {})
                        .get("boundary_layer_height", "m")
                        .lower()
                    )
                    if unit in ("ft", "feet"):
                        df["boundary_layer_height"] = (
                            df["boundary_layer_height"] * FT_TO_METERS
                        )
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

    t_arr = df[t_cols].to_numpy(dtype=float)
    td_arr = df[td_cols].to_numpy(dtype=float)
    rh_arr = np.clip(df[rh_cols].to_numpy(dtype=float), 1.0, 100.0)
    ws_ms = df[ws_cols].to_numpy(dtype=float)
    pr_arr = df[pr_cols].to_numpy(dtype=float)

    dp_spread = np.maximum(t_arr - td_arr, 0.0)
    vis_m = (
        6000.0
        * np.exp(-0.085 * np.maximum(rh_arr - 70.0, 0.0))
        * (1.0 + 1.4 * dp_spread)
    )

    wind_factor = np.where(ws_ms > 2.5, 1.0 + 0.45 * (ws_ms - 2.5), 1.0)
    vis_m *= wind_factor

    rain_factor = np.where(
        pr_arr > 0.1, np.maximum(2500.0 / (1.0 + 0.3 * pr_arr), 1500.0), 0.0
    )
    vis_m = np.maximum(vis_m, rain_factor)
    vis_m = np.clip(vis_m, 50.0, 10000.0)

    vis_cols = [column.replace("temperature_2m", "visibility") for column in t_cols]
    return pd.DataFrame(vis_m, columns=vis_cols, index=df.index)


def compute_ensemble_ml_fog_probs(
    df_full: pd.DataFrame, vis_full: pd.DataFrame, artifact: dict
) -> pd.DataFrame:
    """
    Applies the trained 30-feature Logistic Regression JSON model independently
    to each of the 51 ECMWF ensemble members on the 3-hourly synoptic grid,
    shifts target validity by +6h, and aligns back to the forecast timeline.
    """
    t_cols = get_member_cols(df_full, "temperature_2m")
    td_cols = get_member_cols(df_full, "dew_point_2m")
    rh_cols = get_member_cols(df_full, "relative_humidity_2m")
    ws_cols = get_member_cols(df_full, "wind_speed_10m")
    wd_cols = get_member_cols(df_full, "wind_direction_10m")
    pr_cols = get_member_cols(df_full, "precipitation")
    p_cols = get_member_cols(df_full, "pressure_msl")
    v_cols = list(vis_full.columns)

    n_members = len(t_cols)

    mask_3h = (df_full["time"].dt.hour % 3 == 0).to_numpy()
    times_3h = df_full.loc[mask_3h, "time"].reset_index(drop=True)

    if getattr(times_3h.dt, "tz", None) is not None:
        times_utc = times_3h.dt.tz_convert("UTC").dt.tz_localize(None)
    else:
        times_utc = times_3h - pd.Timedelta(hours=5, minutes=30)

    hour = times_utc.dt.hour.to_numpy(dtype=float)
    doy = times_utc.dt.dayofyear.to_numpy(dtype=float)
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
    season_sin = np.sin(2.0 * np.pi * doy / 365.25)
    season_cos = np.cos(2.0 * np.pi * doy / 365.25)

    cols = artifact["feature_columns"]
    medians = np.array(artifact["imputer"]["statistics"], dtype=float)
    means = np.array(artifact["scaler"]["mean"], dtype=float)
    scales = np.array(artifact["scaler"]["scale"], dtype=float)
    coefs = np.array(artifact["model"]["coef"], dtype=float)
    intercept = float(artifact["model"]["intercept"])

    member_prob_series = {}

    for m_idx in range(n_members):
        T = df_full.loc[mask_3h, t_cols[m_idx]].to_numpy(dtype=float)
        Td = df_full.loc[mask_3h, td_cols[m_idx]].to_numpy(dtype=float)
        Hr = df_full.loc[mask_3h, rh_cols[m_idx]].to_numpy(dtype=float)
        ff = df_full.loc[mask_3h, ws_cols[m_idx]].to_numpy(dtype=float)
        Prec_mm = np.nan_to_num(
            df_full.loc[mask_3h, pr_cols[m_idx]].to_numpy(dtype=float), nan=0.0
        )
        Vis = vis_full.loc[mask_3h, v_cols[m_idx]].to_numpy(dtype=float)

        if wd_cols:
            wd_col = wd_cols[min(m_idx, len(wd_cols) - 1)]
            Wind_Deg = df_full.loc[mask_3h, wd_col].to_numpy(dtype=float)
        else:
            Wind_Deg = np.full_like(T, 270.0)

        if p_cols:
            p_col = p_cols[min(m_idx, len(p_cols) - 1)]
            P = df_full.loc[mask_3h, p_col].to_numpy(dtype=float)
        else:
            P = np.full_like(T, 1017.0)

        base_df = pd.DataFrame(
            {
                "T": T,
                "Td": Td,
                "Hr": Hr,
                "ff": ff,
                "P": P,
                "Vis": Vis,
                "Wind_Deg": Wind_Deg,
            }
        ).interpolate(method="linear", limit_direction="both")

        T = base_df["T"].to_numpy()
        Td = base_df["Td"].to_numpy()
        Hr = base_df["Hr"].to_numpy()
        ff = base_df["ff"].to_numpy()
        P = base_df["P"].to_numpy()
        Vis = base_df["Vis"].to_numpy()
        Wind_Deg = base_df["Wind_Deg"].to_numpy()

        # Apparent temperature proxy (Steadman / Australian BoM formula)
        e_hpa = (Hr / 100.0) * 6.105 * np.exp((17.27 * T) / (237.7 + T))
        Ta = T + 0.33 * e_hpa - 0.70 * ff - 4.00

        T_Td = T - Td
        Fog_Label = (Vis <= 1000.0).astype(float)

        Wind_sin = np.sin(np.deg2rad(Wind_Deg))
        Wind_cos = np.cos(np.deg2rad(Wind_Deg))

        s_spread = pd.Series(T_Td)
        s_vis = pd.Series(Vis)
        s_t = pd.Series(T)
        s_p = pd.Series(P)
        s_hr = pd.Series(Hr)
        s_fog = pd.Series(Fog_Label)

        Spread_trend_6h = s_spread.diff(2).fillna(0.0).to_numpy()
        Vis_trend_6h = s_vis.diff(2).fillna(0.0).to_numpy()
        T_trend_6h = s_t.diff(2).fillna(0.0).to_numpy()
        P_trend_6h = s_p.diff(2).fillna(0.0).to_numpy()

        Vis_lag_24h = s_vis.shift(8).bfill().to_numpy()
        T_Td_lag_24h = s_spread.shift(8).bfill().to_numpy()
        Rh_lag_24h = s_hr.shift(8).bfill().to_numpy()
        Fog_roll_6h = s_fog.rolling(2, min_periods=1).mean().to_numpy()
        P_lag_24h = s_p.shift(8).bfill().to_numpy()

        Near_Saturation = (T_Td <= 1.5).astype(float)
        Calm_Wind = (ff <= 2.0).astype(float)
        High_Rh = (Hr >= 92.0).astype(float)
        Fog_Regime_Interaction = Near_Saturation * Calm_Wind
        Wind_Spread_Interaction = ff * T_Td

        feat_map = {
            "T": T,
            "Td": Td,
            "Hr": Hr,
            "Ta": Ta,
            "ff": ff,
            "P": P,
            "Vis": Vis,
            "Prec_mm": Prec_mm,
            "T-Td": T_Td,
            "Fog_Label": Fog_Label,
            "Wind_sin": Wind_sin,
            "Wind_cos": Wind_cos,
            "Hour_sin": hour_sin,
            "Hour_cos": hour_cos,
            "Season_sin": season_sin,
            "Season_cos": season_cos,
            "Spread_trend_6h": Spread_trend_6h,
            "Vis_trend_6h": Vis_trend_6h,
            "T_trend_6h": T_trend_6h,
            "P_trend_6h": P_trend_6h,
            "Vis_lag_24h": Vis_lag_24h,
            "T_Td_lag_24h": T_Td_lag_24h,
            "Rh_lag_24h": Rh_lag_24h,
            "Fog_roll_6h": Fog_roll_6h,
            "P_lag_24h": P_lag_24h,
            "Near_Saturation": Near_Saturation,
            "Calm_Wind": Calm_Wind,
            "High_Rh": High_Rh,
            "Fog_Regime_Interaction": Fog_Regime_Interaction,
            "Wind_Spread_Interaction": Wind_Spread_Interaction,
        }

        X = np.column_stack([feat_map[c] for c in cols])
        nan_r, nan_c = np.where(np.isnan(X))
        if len(nan_r) > 0:
            X[nan_r, nan_c] = medians[nan_c]

        X_scaled = (X - means) / scales
        logits = X_scaled @ coefs + intercept
        probs_6h = 1.0 / (1.0 + np.exp(-logits))

        valid_times = times_3h + pd.Timedelta(hours=6)
        s_valid = pd.Series(probs_6h, index=valid_times)
        s_valid = s_valid[~s_valid.index.duplicated(keep="last")]

        aligned = (
            s_valid.reindex(df_full["time"])
            .interpolate(method="linear", limit_direction="both")
            .to_numpy()
        )
        member_col = t_cols[m_idx].replace("temperature_2m", "ml_fog_prob")
        member_prob_series[member_col] = aligned

    return pd.DataFrame(member_prob_series, index=df_full.index)


def filter_future_horizon(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Trims the past_days=1 spin-up buffer after 24h lags & +6h shifts are computed."""
    now_local = (
        pd.Timestamp.now(tz=df["time"].dt.tz)
        if getattr(df["time"].dt, "tz", None)
        else pd.Timestamp.now()
    )
    start_ts = now_local.floor("h")
    end_ts = start_ts + pd.Timedelta(days=days)
    future = df[(df["time"] >= start_ts) & (df["time"] <= end_ts)].copy()
    if future.empty:
        return df.tail(days * 24).copy()
    return future


def classify_hourly_fog(
    rh: float, t: float, td: float, ws: float, pr: float, vis_m: float
) -> str:
    is_fog = (
        rh > 95.0
        and (t - td) <= 0.8
        and ws < 2.5
        and pr < 0.1
        and vis_m < 1000.0
    )
    if not is_fog:
        return "No FOG"
    if vis_m < 50.0:
        return "Very Dense Fog"
    if vis_m < 200.0:
        return "Dense Fog"
    if vis_m < 500.0:
        return "Moderate Fog"
    return "Shallow Fog"


def classify_ml_hourly_fog(prob: float, vis_m: float, threshold: float) -> str:
    if prob < threshold:
        return "No FOG"
    if prob >= 0.80 or vis_m < 200.0:
        return "Dense Fog"
    if prob >= 0.60 or vis_m < 500.0:
        return "Moderate Fog"
    return "Shallow Fog"


def compute_daily_region_fog(
    region_name: str,
    lat: float,
    lon: float,
    days: int,
    ml_artifact=None,
    ml_threshold: float = 0.40,
) -> dict:
    df_full, err = fetch_ecmwf_ensemble_51(lat, lon, days, "ecmwf_ifs025")
    if df_full is None or df_full.empty:
        return {"Region": region_name, "_error": err or "Unavailable"}

    vis_full = compute_ensemble_visibility(df_full)
    use_ml = ml_artifact is not None and is_amritsar_station(lat, lon)

    if use_ml:
        ml_probs_full = compute_ensemble_ml_fog_probs(
            df_full, vis_full, ml_artifact
        )
        df = filter_future_horizon(df_full, days)
        v_mean = vis_full.loc[df.index].mean(axis=1)
        p_mean = ml_probs_full.loc[df.index].mean(axis=1)
        hourly_labels = [
            classify_ml_hourly_fog(p, v, ml_threshold)
            for p, v in zip(p_mean, v_mean)
        ]
    else:
        df = filter_future_horizon(df_full, days)
        t_mean = df[get_member_cols(df, "temperature_2m")].mean(axis=1)
        td_mean = df[get_member_cols(df, "dew_point_2m")].mean(axis=1)
        rh_mean = df[get_member_cols(df, "relative_humidity_2m")].mean(axis=1)
        ws_mean = df[get_member_cols(df, "wind_speed_10m")].mean(axis=1)
        pr_mean = df[get_member_cols(df, "precipitation")].mean(axis=1)
        v_mean = vis_full.loc[df.index].mean(axis=1)
        hourly_labels = [
            classify_hourly_fog(rh, t, td, ws, pr, v)
            for rh, t, td, ws, pr, v in zip(
                rh_mean, t_mean, td_mean, ws_mean, pr_mean, v_mean
            )
        ]

    temp_df = pd.DataFrame(
        {"date": df["time"].dt.normalize(), "label": hourly_labels}
    )
    daily_status = {}
    for date_val, group in temp_df.groupby("date", sort=True):
        worst_label = max(group["label"], key=lambda x: FOG_SEVERITY_RANK[x])
        daily_status[pd.Timestamp(date_val)] = worst_label

    return {"Region": region_name, "daily": daily_status}


def generate_fog_pattern_excel(
    days: int = 7, ml_artifact=None, ml_threshold: float = 0.40
) -> bytes:
    """Build the multi-city Fog Pattern Excel sheet matching the requested template."""
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(
                compute_daily_region_fog,
                region,
                coords[0],
                coords[1],
                days,
                ml_artifact,
                ml_threshold,
            )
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
        report_df.to_excel(
            writer, index=False, startrow=1, sheet_name="Fog Pattern"
        )
        ws = writer.sheets["Fog Pattern"]

        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

        ws.cell(row=1, column=1, value=title_text)
        ws.merge_cells(
            start_row=1,
            start_column=1,
            end_row=1,
            end_column=len(date_headers) + 1,
        )
        title_cell = ws.cell(row=1, column=1)
        title_cell.font = Font(bold=True, size=12, color="1F2937")
        title_cell.alignment = Alignment(horizontal="left", vertical="center")
        ws.row_dimensions[1].height = 24

        header_fill = PatternFill(
            start_color="1E3A8A", end_color="1E3A8A", fill_type="solid"
        )
        header_font = Font(bold=True, color="FFFFFF", size=10)
        day_fill = PatternFill(
            start_color="E2E8F0", end_color="E2E8F0", fill_type="solid"
        )
        day_font = Font(bold=True, color="1E293B", size=10)
        fog_fill = PatternFill(
            start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"
        )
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
                    cell.alignment = Alignment(
                        horizontal="left", vertical="center"
                    )
                elif r_idx == 3:
                    cell.fill = day_fill
                    cell.font = day_font
                    cell.alignment = Alignment(
                        horizontal="center", vertical="center"
                    )
                else:
                    cell.alignment = Alignment(
                        horizontal="center", vertical="center"
                    )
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
default_idx = (
    city_names.index(matched_city)
    if matched_city in city_names
    else city_names.index("Custom Location")
)

selected_city = st.sidebar.selectbox(
    "🌆 Quick Select Station", city_names, index=default_idx
)

if selected_city != matched_city and selected_city != "Custom Location":
    coords = MAJOR_CITIES[selected_city]
    if coords:
        st.session_state.lat = float(coords[0])
        st.session_state.lon = float(coords[1])
        st.rerun()

col1, col2 = st.sidebar.columns(2)
with col1:
    lat_input = st.number_input(
        "Lat (°N)", -90.0, 90.0, st.session_state.lat, 0.001, format="%.3f"
    )
with col2:
    lon_input = st.number_input(
        "Lon (°E)", -180.0, 180.0, st.session_state.lon, 0.001, format="%.3f"
    )

if lat_input != st.session_state.lat or lon_input != st.session_state.lon:
    st.session_state.lat = lat_input
    st.session_state.lon = lon_input
    st.rerun()

st.sidebar.markdown("---")
DAYS = st.sidebar.slider("Forecast Lookahead Horizon (Days)", 1, 10, 7)

st.sidebar.markdown("---")
st.sidebar.subheader("🧠 ML Fog Model Artifact")
uploaded_model_json = st.sidebar.file_uploader(
    "Upload Trained ML JSON (optional)", type=["json"]
)
(ML_ARTIFACT, ML_THRESHOLD), loaded_json_src = get_ml_fog_artifact(
    uploaded_model_json
)

if ML_ARTIFACT is not None:
    st.sidebar.success(
        f"✅ Loaded `{loaded_json_src}` (30 features, cutoff ≥ {ML_THRESHOLD:.2f})"
    )
else:
    st.sidebar.warning(
        "⚠️ Commit `amritsar_fog_forecast_results.json` next to `app.py` in your GitHub repo or upload it above."
    )

st.sidebar.markdown("---")
st.sidebar.subheader("📥 Multi-City Fog Report")
if st.sidebar.button("Prepare All-Cities Fog Report", use_container_width=True):
    with st.sidebar.spinner("Compiling fog forecast for all 13 regions..."):
        st.session_state["fog_report_xlsx"] = generate_fog_pattern_excel(
            DAYS, ML_ARTIFACT, ML_THRESHOLD
        )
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
def render_fog_summary(
    times,
    t_mean,
    td_mean,
    rh_mean,
    ws_mean,
    pr_mean,
    v_mean,
    df_pbl,
    ml_prob_mean=None,
    ml_member_pct=None,
    use_ml=False,
):
    if use_ml and ml_prob_mean is not None:
        is_fog = ml_prob_mean >= ML_THRESHOLD
        is_dense = is_fog & ((ml_prob_mean >= 0.70) | (v_mean < 500.0))
        is_mist = (~is_fog) & (ml_prob_mean >= 0.25)
    else:
        is_fog = (
            (rh_mean > 95.0)
            & ((t_mean - td_mean) <= 0.8)
            & (ws_mean < 2.5)
            & (pr_mean < 0.1)
            & (v_mean < 1000.0)
        )
        if (
            df_pbl is not None
            and not df_pbl.empty
            and "boundary_layer_height" in df_pbl.columns
        ):
            pbl_aligned = (
                df_pbl.set_index("time")["boundary_layer_height"]
                .reindex(times)
                .reset_index(drop=True)
            )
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
        peak_idx = (
            ml_prob_mean[is_fog].idxmax()
            if (use_ml and ml_prob_mean is not None)
            else v_mean[is_fog].idxmin()
        )
    else:
        longest_spell = 0
        first_fog_time = "—"
        peak_idx = (
            ml_prob_mean.idxmax()
            if (use_ml and ml_prob_mean is not None)
            else v_mean.idxmin()
        )
    peak_time = times.loc[peak_idx].strftime("%b %d %H:%M")

    ml_tag = (
        f" | Peak ML Prob: **{ml_prob_mean.max()*100:.1f}%** "
        f"({ml_member_pct.max():.0f}% of 51 members ≥ {ML_THRESHOLD:.2f})"
        if (use_ml and ml_prob_mean is not None)
        else ""
    )

    if dense_hours >= 2:
        regime = "Dense / High-Risk Fog"
        st.error(
            f"🔴 **DENSE FOG ALERT ({dense_hours} hrs):** Minimum visibility **{min_vis:.0f} m** "
            f"around **{peak_time}**. Longest continuous fog spell: **{longest_spell} hrs** "
            f"(onset **{first_fog_time}**){ml_tag}."
        )
    elif fog_hours:
        regime = "Moderate / Shallow Fog"
        st.warning(
            f"🟡 **FOG ADVISORY ({fog_hours} hrs):** Minimum visibility around "
            f"**{min_vis:.0f} m** (onset **{first_fog_time}**, max spell **{longest_spell} hrs**){ml_tag}."
        )
    elif mist_hours:
        regime = "Fog Watch / Mist"
        st.info(
            f"🔵 **FOG WATCH / MIST ({mist_hours} hrs):** Minimum visibility "
            f"**{min_vis:.0f} m** around **{peak_time}**{ml_tag}."
        )
    else:
        regime = "No Significant Fog"
        st.success(
            f"🟢 **CLEAR / LOW FOG RISK:** No sustained fog episodes detected. "
            f"Minimum ensemble mean visibility: **{min_vis:.0f} m**{ml_tag}."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dominant Fog Regime", regime)
    m2.metric(
        f"ML Fog Alert Hours (≥{ML_THRESHOLD:.2f})"
        if use_ml
        else "Total Fog Hours (<1000 m)",
        f"{fog_hours} hrs",
        f"Max spell: {longest_spell} hrs",
    )
    if use_ml and ml_prob_mean is not None:
        m3.metric(
            "Peak 51-Member ML Fog Prob",
            f"{ml_prob_mean.max()*100:.1f}%",
            f"Max agreement: {ml_member_pct.max():.0f}% members",
        )
    else:
        m3.metric("Dense Fog Hours (<500 m)", f"{dense_hours} hrs")
    m4.metric("Min Ensemble Visibility", f"{min_vis:.0f} m", f"At {peak_time}")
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


location_name = get_location_name(
    st.session_state.lat, st.session_state.lon, selected_city
)
use_ml_active = ML_ARTIFACT is not None and is_amritsar_station(
    st.session_state.lat, st.session_state.lon
)

st.subheader(f"🌫️ Ensemble Fog Forecast — {location_name}")
if use_ml_active:
    st.caption(
        f"Coordinates: `{st.session_state.lat:.3f}°N, {st.session_state.lon:.3f}°E` | "
        f"Scored across all **51 ECMWF IFS Ensemble members** using trained 30-feature "
        f"Logistic Regression (`ROC-AUC = 0.9186`, alert threshold `≥ {ML_THRESHOLD:.2f}`)."
    )
else:
    st.caption(
        f"Coordinates: `{st.session_state.lat:.3f}°N, {st.session_state.lon:.3f}°E` | "
        "Fog conditions: RH >95%, T near dew point, wind <2.5 m/s, no rain, "
        "visibility <1000 m, and PBL height 50–300 m."
    )

tab_ecmwf = st.tabs(["EU ECMWF_ENS (51 Members)"])[0]

with tab_ecmwf:
    with st.spinner(
        f"Aggregating 51 ensemble members and generating forecast charts for {location_name}..."
    ):
        df_full, api_err = fetch_ecmwf_ensemble_51(
            st.session_state.lat, st.session_state.lon, DAYS, "ecmwf_ifs025"
        )
        df_pbl = fetch_ecmwf_ifs_pbl(
            st.session_state.lat, st.session_state.lon, DAYS
        )

        if df_full is None or df_full.empty:
            st.error(
                f"Unable to compile ECMWF IFS Ensemble timeline matrices: {api_err}"
            )
        else:
            try:
                vis_full = compute_ensemble_visibility(df_full)

                ml_prob_mean = None
                ml_prob_p10 = None
                ml_prob_p90 = None
                ml_member_pct = None
                ml_probs_df = None

                if ML_ARTIFACT is not None:
                    ml_probs_full = compute_ensemble_ml_fog_probs(
                        df_full, vis_full, ML_ARTIFACT
                    )

                df = filter_future_horizon(df_full, DAYS)
                vis_df = vis_full.loc[df.index]

                if ML_ARTIFACT is not None:
                    ml_probs_df = ml_probs_full.loc[df.index]
                    ml_prob_mean = ml_probs_df.mean(axis=1)
                    ml_prob_p10 = ml_probs_df.quantile(0.10, axis=1)
                    ml_prob_p90 = ml_probs_df.quantile(0.90, axis=1)
                    ml_member_pct = (
                        (ml_probs_df >= ML_THRESHOLD).mean(axis=1) * 100.0
                    )

                t_cols = get_member_cols(df, "temperature_2m")
                td_cols = get_member_cols(df, "dew_point_2m")
                rh_cols = get_member_cols(df, "relative_humidity_2m")
                pr_cols = get_member_cols(df, "precipitation")
                ws_cols = get_member_cols(df, "wind_speed_10m")
                cc_cols = get_member_cols(df, "cloud_cover")

                t_mean = df[t_cols].mean(axis=1)
                t_p10 = df[t_cols].quantile(0.10, axis=1)
                t_p90 = df[t_cols].quantile(0.90, axis=1)
                td_mean = df[td_cols].mean(axis=1)

                rh_mean = df[rh_cols].mean(axis=1)
                rh_p10 = df[rh_cols].quantile(0.10, axis=1)
                rh_p90 = df[rh_cols].quantile(0.90, axis=1)

                pr_mean = df[pr_cols].mean(axis=1)

                ws_df = df[ws_cols]
                ws_mean = ws_df.mean(axis=1)
                ws_p10 = ws_df.quantile(0.10, axis=1)
                ws_p90 = ws_df.quantile(0.90, axis=1)

                cc_mean = df[cc_cols].mean(axis=1)
                cc_p10 = df[cc_cols].quantile(0.10, axis=1)
                cc_p90 = df[cc_cols].quantile(0.90, axis=1)

                v_mean = vis_df.mean(axis=1)
                v_p10 = vis_df.quantile(0.10, axis=1)
                v_p90 = vis_df.quantile(0.90, axis=1)

                render_fog_summary(
                    df["time"],
                    t_mean,
                    td_mean,
                    rh_mean,
                    ws_mean,
                    pr_mean,
                    v_mean,
                    df_pbl,
                    ml_prob_mean=ml_prob_mean,
                    ml_member_pct=ml_member_pct,
                    use_ml=use_ml_active,
                )

                if ml_prob_mean is not None and ml_probs_df is not None:
                    st.markdown(
                        "#### Trained ML Fog Probability (51 ECMWF Ensemble Members)"
                    )
                    fig, ax = plt.subplots(figsize=(12, 4))
                    fig.patch.set_alpha(0)
                    style_ax(ax)
                    for col in ml_probs_df.columns:
                        ax.plot(
                            df["time"],
                            ml_probs_df[col] * 100.0,
                            color="#f43f5e",
                            linewidth=0.4,
                            alpha=0.10,
                        )
                    ax.fill_between(
                        df["time"],
                        ml_prob_p10 * 100.0,
                        ml_prob_p90 * 100.0,
                        color="#f43f5e",
                        alpha=0.20,
                        label="Ensemble P10–P90 Spread",
                    )
                    ax.plot(
                        df["time"],
                        ml_prob_mean * 100.0,
                        color="#fb7185",
                        linewidth=2.2,
                        label="51-Member Mean ML Fog Probability (%)",
                    )
                    ax.plot(
                        df["time"],
                        ml_member_pct,
                        color="#38bdf8",
                        linewidth=1.5,
                        linestyle=":",
                        label=f"% Members Triggering Fog (≥ {ML_THRESHOLD:.2f})",
                    )
                    ax.axhline(
                        ML_THRESHOLD * 100.0,
                        color="#eab308",
                        linestyle="--",
                        label=f"CV Alert Cutoff ({ML_THRESHOLD*100:.0f}%)",
                    )
                    ax.set_ylabel("Fog Probability / Agreement (%)", weight="bold")
                    ax.set_ylim(0, 105)
                    ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig, clear_figure=True)

                st.markdown("#### Temperature & Dew Point")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(
                    df["time"],
                    t_p10,
                    t_p90,
                    color="#f97316",
                    alpha=0.18,
                    label="Temp P10–P90",
                )
                ax.plot(
                    df["time"],
                    t_mean,
                    color="#f97316",
                    linewidth=2,
                    label="Mean Temperature (°C)",
                )
                ax.plot(
                    df["time"],
                    td_mean,
                    color="#38bdf8",
                    linewidth=1.5,
                    linestyle=":",
                    label="Mean Dew Point (°C)",
                )
                ax.set_ylabel("Temperature (°C)", weight="bold")
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Relative Humidity")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(
                    df["time"],
                    rh_p10,
                    rh_p90,
                    color="#10b981",
                    alpha=0.18,
                    label="RH P10–P90",
                )
                ax.plot(
                    df["time"],
                    rh_mean,
                    color="#10b981",
                    linewidth=2,
                    label="Mean RH (%)",
                )
                ax.axhline(
                    95, color="#ef4444", linestyle="--", label="Fog Threshold (95%)"
                )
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
                    ax.plot(
                        df["time"],
                        df[column],
                        color="#60a5fa",
                        linewidth=0.5,
                        alpha=0.15,
                    )
                ax.bar(
                    df["time"],
                    pr_mean,
                    color="#2563eb",
                    width=0.03,
                    label="Ensemble Mean Rain (mm)",
                )
                ax.set_ylabel("Precipitation (mm)", weight="bold")
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Wind Velocity")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(
                    df["time"],
                    ws_p10,
                    ws_p90,
                    color="#eab308",
                    alpha=0.18,
                    label="Wind P10–P90",
                )
                ax.plot(
                    df["time"],
                    ws_mean,
                    color="#eab308",
                    linewidth=2,
                    label="Mean Wind (m/s)",
                )
                ax.axhline(
                    2.5,
                    color="#ef4444",
                    linestyle="--",
                    label="Fog Maximum Wind (2.5 m/s)",
                )
                ax.set_ylabel("Wind Velocity (m/s)", weight="bold")
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Total Cloud Cover")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(
                    df["time"],
                    cc_p10,
                    cc_p90,
                    color="#94a3b8",
                    alpha=0.22,
                    label="Cloud Cover P10–P90",
                )
                ax.plot(
                    df["time"],
                    cc_mean,
                    color="#e2e8f0",
                    linewidth=2,
                    label="Mean Cloud Cover (%)",
                )
                ax.axhline(
                    20,
                    color="#10b981",
                    linestyle="--",
                    label="Clear-Sky Threshold (<20%)",
                )
                ax.set_ylabel("Cloud Cover (%)", weight="bold")
                ax.set_ylim(0, 105)
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown("#### Visibility")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(
                    df["time"],
                    v_p10,
                    v_p90,
                    color="#38bdf8",
                    alpha=0.18,
                    label="Visibility P10–P90",
                )
                ax.plot(
                    df["time"],
                    v_mean,
                    color="#38bdf8",
                    linewidth=2,
                    label="Mean Visibility (m)",
                )
                ax.axhspan(
                    0,
                    1000,
                    color="#ef4444",
                    alpha=0.10,
                    label="Fog Zone (<1000 m)",
                )
                ax.axhline(
                    1000,
                    color="#ef4444",
                    linestyle="--",
                    label="Fog Threshold (1000 m)",
                )
                ax.set_ylabel("Visibility (m)", weight="bold")
                ax.set_ylim(0, 10000)
                ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                plt.tight_layout()
                st.pyplot(fig, clear_figure=True)

                st.markdown(
                    "#### Planetary Boundary Layer (PBL) Height — ECMWF IFS"
                )
                if (
                    df_pbl is not None
                    and not df_pbl.empty
                    and df_pbl["boundary_layer_height"].notna().any()
                ):
                    fig, ax = plt.subplots(figsize=(12, 4))
                    fig.patch.set_alpha(0)
                    style_ax(ax)
                    ax.plot(
                        df_pbl["time"],
                        df_pbl["boundary_layer_height"],
                        color="#a855f7",
                        linewidth=2,
                        label="PBL Height (m)",
                    )
                    ax.axhspan(
                        50,
                        300,
                        color="#10b981",
                        alpha=0.14,
                        label="Favorable Fog PBL (50–300 m)",
                    )
                    ax.axhline(50, color="#10b981", linestyle="--")
                    ax.axhline(300, color="#10b981", linestyle="--")
                    ax.set_ylabel("PBL Height (m)", weight="bold")
                    ax.set_ylim(bottom=0)
                    ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                else:
                    st.info(
                        "PBL height data was not returned by ECMWF IFS for this location/horizon."
                    )

                # ================= 3-HOURLY 51-MEMBER ML FOG CSV EXPORT =================
                if ml_prob_mean is not None and ml_probs_df is not None:
                    st.markdown("---")
                    st.markdown(
                        "#### 📋 3-Hourly 51-Member ML Fog Probabilities & Ensemble Percentiles"
                    )

                    mask_3h_out = df["time"].dt.hour % 3 == 0
                    df_3h_out = df.loc[mask_3h_out].copy()
                    ml_3h_out = ml_probs_df.loc[mask_3h_out].copy()
                    vis_3h_out = vis_df.loc[mask_3h_out].copy()

                    summary_3h = pd.DataFrame(
                        {
                            "Valid_Time": df_3h_out["time"].dt.strftime(
                                "%Y-%m-%d %H:%M"
                            ),
                            "ML_Prob_Mean": ml_3h_out.mean(axis=1).round(4),
                            "ML_Prob_P10": ml_3h_out.quantile(0.10, axis=1).round(
                                4
                            ),
                            "ML_Prob_Median": ml_3h_out.quantile(
                                0.50, axis=1
                            ).round(4),
                            "ML_Prob_P90": ml_3h_out.quantile(0.90, axis=1).round(
                                4
                            ),
                            "Members_Alert_Pct": (
                                (ml_3h_out >= ML_THRESHOLD).mean(axis=1) * 100.0
                            ).round(1),
                            "ML_Fog_Alert": (
                                ml_3h_out.mean(axis=1) >= ML_THRESHOLD
                            ).astype(int),
                            "Temp_Mean_C": df_3h_out[t_cols].mean(axis=1).round(2),
                            "DewPoint_Mean_C": df_3h_out[td_cols]
                            .mean(axis=1)
                            .round(2),
                            "Spread_Mean_C": (
                                df_3h_out[t_cols].mean(axis=1)
                                - df_3h_out[td_cols].mean(axis=1)
                            ).round(2),
                            "RH_Mean_Pct": df_3h_out[rh_cols].mean(axis=1).round(1),
                            "Wind_Mean_ms": df_3h_out[ws_cols].mean(axis=1).round(2),
                            "Vis_Mean_m": vis_3h_out.mean(axis=1).round(0),
                        }
                    )

                    member_export_df = ml_3h_out.round(4).reset_index(drop=True)
                    full_csv_df = pd.concat(
                        [summary_3h.reset_index(drop=True), member_export_df],
                        axis=1,
                    )

                    st.dataframe(
                        summary_3h, use_container_width=True, hide_index=True
                    )

                    csv_bytes = full_csv_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ Download 3-Hourly 51-Member ML Fog Forecast (.csv)",
                        data=csv_bytes,
                        file_name=(
                            f"ecmwf_51ens_ml_fog_{location_name.lower().replace(' ', '_')}_"
                            f"{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv"
                        ),
                        mime="text/csv",
                        use_container_width=True,
                    )

            except Exception as plot_error:
                st.error(
                    f"Failed to assemble ECMWF IFS Ensemble time-series charts: {plot_error}"
                )
