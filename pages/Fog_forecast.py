import os
import time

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
    "Mumbai": [19.076, 72.878],
    "Delhi": [28.614, 77.209],
    "Gurugram": [28.459, 77.027],
    "Bengaluru": [12.972, 77.595],
    "Chennai": [13.083, 80.271],
    "Kolkata": [22.573, 88.364],
    "Custom Location": None,
}

FOG_WARNING_CLASSES = (
    ("Shallow Fog", 500, 1000),
    ("Moderate Fog", 200, 500),
    ("Dense Fog", 50, 200),
    ("Very Dense Fog", 0, 50),
)


@st.cache_data
def load_config(config_path: str = "config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r") as file:
            data = yaml.safe_load(file) or {}
        if "major_cities" in data and isinstance(data["major_cities"], dict):
            data["major_cities"].setdefault("Custom Location", None)
            return data
    return {"major_cities": DEFAULT_CITIES}


CONFIG = load_config()
MAJOR_CITIES = CONFIG["major_cities"]

valid_initial_cities = [city for city, coords in MAJOR_CITIES.items() if coords]
first_city = valid_initial_cities[0] if valid_initial_cities else "Mumbai"
default_lat, default_lon = MAJOR_CITIES.get(first_city, [19.076, 72.878])

if "lat" not in st.session_state:
    st.session_state.lat = float(default_lat)
if "lon" not in st.session_state:
    st.session_state.lon = float(default_lon)


def find_matched_city(lat: float, lon: float) -> str:
    for city, coords in MAJOR_CITIES.items():
        if coords and round(coords[0], 3) == round(lat, 3) and round(coords[1], 3) == round(lon, 3):
            return city
    return "Custom Location"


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

FT_TO_METERS = 0.3048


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
    member_cols = sorted(
        col for col in df.columns
        if col == variable or col.startswith(f"{variable}_member")
    )
    return member_cols


@st.cache_data(ttl=1800, show_spinner="Fetching ECMWF ensemble data from Open-Meteo...")
def fetch_ecmwf_ensemble_51(lat: float, lon: float, days: int = 10, model: str = "ecmwf_ifs025"):
    """Fetch ensemble forecast variables; PBL is intentionally not expected here."""
    url = "https://ensemble-api.open-meteo.com/v1/ensemble"
    params = {
        "latitude": lat,
        "longitude": lon,
        "models": model,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "dew_point_2m",
            "precipitation",
            "cloud_cover",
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
                            return df
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)

        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))

    st.error(f"Could not fetch ECMWF ensemble data after 3 attempts: {last_error}")
    return None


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

    t_arr = df[t_cols].to_numpy(dtype=float)
    td_arr = df[td_cols].to_numpy(dtype=float)
    rh_arr = np.clip(df[rh_cols].to_numpy(dtype=float), 1.0, 100.0)
    ws_ms = df[ws_cols].to_numpy(dtype=float) / 3.6
    pr_arr = df[pr_cols].to_numpy(dtype=float)

    dp_spread = np.maximum(t_arr - td_arr, 0.0)
    vis_m = 6000.0 * np.exp(-0.085 * np.maximum(rh_arr - 70.0, 0.0)) * (1.0 + 1.4 * dp_spread)

    wind_factor = np.where(ws_ms > 2.5, 1.0 + 0.45 * (ws_ms - 2.5), 1.0)
    vis_m *= wind_factor

    rain_factor = np.where(pr_arr > 0.1, np.maximum(2500.0 / (1.0 + 0.3 * pr_arr), 1500.0), 0.0)
    vis_m = np.maximum(vis_m, rain_factor)
    vis_m = np.clip(vis_m, 50.0, 10000.0)

    vis_cols = [column.replace("temperature_2m", "visibility") for column in t_cols]
    return pd.DataFrame(vis_m, columns=vis_cols, index=df.index)


def classify_fog_warning(visibility_m: float) -> str:
    if pd.isna(visibility_m):
        return ""
    for warning, lower_bound, upper_bound in FOG_WARNING_CLASSES:
        if lower_bound <= visibility_m < upper_bound:
            return warning
    return ""


def build_fog_warning_download(location_name, times, v_mean, is_fog=None) -> bytes:
    warnings = []
    fog_mask = is_fog if is_fog is not None else [True] * len(times)

    for time_value, visibility_m, fog_flag in zip(times, v_mean, fog_mask):
        if not fog_flag:
            continue
        warning = classify_fog_warning(float(visibility_m))
        if warning:
            warnings.append(
                {
                    "Location": location_name,
                    "Valid Time": pd.Timestamp(time_value).strftime("%Y-%m-%d %H:%M"),
                    "Warning": warning,
                    "Visibility (m)": int(round(float(visibility_m))),
                }
            )

    if not warnings:
        warnings.append(
            {
                "Location": location_name,
                "Valid Time": pd.Timestamp(times.iloc[0]).strftime("%Y-%m-%d %H:%M"),
                "Warning": "No Fog Warning",
                "Visibility (m)": "NA",
            }
        )

    return pd.DataFrame(warnings).to_csv(index=False).encode("utf-8")


def render_fog_summary(times, t_mean, td_mean, rh_mean, ws_mean, pr_mean, v_mean, df_pbl):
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
    m4.metric("Min Ensemble Visibility", f"{min_vis:.0f} m", f"At {peak_time}")
    st.markdown("---")
    return is_fog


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
    "Fog conditions: RH >95%, T near dew point, wind <2.5 m/s, no rain, "
    "visibility <1000 m, and PBL height 50–300 m."
)

tab_ecmwf = st.tabs(["EU ECMWF_ENS"])[0]

with tab_ecmwf:
    with st.spinner(f"Aggregating ensemble members and generating forecast charts for {location_name}..."):
        df = fetch_ecmwf_ensemble_51(st.session_state.lat, st.session_state.lon, DAYS, "ecmwf_ifs025")
        df_pbl = fetch_ecmwf_ifs_pbl(st.session_state.lat, st.session_state.lon, DAYS)

        if df is None or df.empty:
            st.error("Unable to compile ECMWF IFS Ensemble timeline matrices from the ensemble API.")
        else:
            try:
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

                ws_df = df[ws_cols] / 3.6
                ws_mean = ws_df.mean(axis=1)
                ws_p10 = ws_df.quantile(0.10, axis=1)
                ws_p90 = ws_df.quantile(0.90, axis=1)

                cc_mean = df[cc_cols].mean(axis=1)
                cc_p10 = df[cc_cols].quantile(0.10, axis=1)
                cc_p90 = df[cc_cols].quantile(0.90, axis=1)

                vis_df = compute_ensemble_visibility(df)
                v_mean = vis_df.mean(axis=1)
                v_p10 = vis_df.quantile(0.10, axis=1)
                v_p90 = vis_df.quantile(0.90, axis=1)

                is_fog = render_fog_summary(
                    df["time"], t_mean, td_mean, rh_mean, ws_mean, pr_mean, v_mean, df_pbl
                )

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

                st.markdown("---")
                st.markdown("### Download Fog Warning")

                fog_warning_csv = build_fog_warning_download(
                    location_name=location_name,
                    times=df["time"],
                    v_mean=v_mean,
                    is_fog=is_fog,
                )

                safe_filename = "".join(c if c.isalnum() else "_" for c in location_name.lower()).strip("_")
                st.download_button(
                    label="⬇️ Download Fog Warning",
                    data=fog_warning_csv,
                    file_name=f"fog_warning_{safe_filename}.csv",
                    mime="text/csv",
                    help="Download only the fog warning locations, times, categories and visibility.",
                )

            except Exception as plot_error:
                st.error(f"Failed to assemble ECMWF IFS Ensemble time-series charts: {plot_error}")
