import os
import yaml
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st

# -------------------------------------------------------------------------------
# 1. PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND)
# -------------------------------------------------------------------------------
st.set_page_config(
    page_title="ECMWF Ensemble Fog Forecast",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------------------------------
# 2. LOAD CITIES CONFIGURATION FROM YAML
# -------------------------------------------------------------------------------
DEFAULT_CITIES = {
    "Mumbai": [19.076, 72.878],
    "Delhi": [28.614, 77.209],
    "Gurugram": [28.459, 77.027],
    "Bengaluru": [12.972, 77.595],
    "Chennai": [13.083, 80.271],
    "Kolkata": [22.573, 88.364],
    "Custom Location": None,
}


@st.cache_data
def load_config(config_path: str = "config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r") as file:
            data = yaml.safe_load(file) or {}
            if "major_cities" in data and isinstance(data["major_cities"], dict):
                if "Custom Location" not in data["major_cities"]:
                    data["major_cities"]["Custom Location"] = None
                return data
    return {"major_cities": DEFAULT_CITIES}


CONFIG = load_config()
MAJOR_CITIES = CONFIG["major_cities"]

# -------------------------------------------------------------------------------
# 3. SESSION STATE & SIDEBAR CITY NAVIGATOR
# -------------------------------------------------------------------------------
valid_initial_cities = [c for c, coords in MAJOR_CITIES.items() if coords]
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

cities_keys = list(MAJOR_CITIES.keys())
matched_city = find_matched_city(st.session_state.lat, st.session_state.lon)
default_idx = (
    cities_keys.index(matched_city)
    if matched_city in cities_keys
    else cities_keys.index("Custom Location")
)

selected_city = st.sidebar.selectbox(
    "🌆 Quick Select Station",
    options=cities_keys,
    index=default_idx,
)

# Sync session coordinates when a YAML city is chosen from dropdown
if selected_city != matched_city and selected_city != "Custom Location":
    coords = MAJOR_CITIES[selected_city]
    if coords:
        st.session_state.lat, st.session_state.lon = float(coords[0]), float(coords[1])
        st.rerun()

# Manual coordinate inputs synced with session state
col1, col2 = st.sidebar.columns(2)
with col1:
    lat_input = st.number_input(
        "Lat (°N)", min_value=-90.0, max_value=90.0, step=0.001, format="%.3f", value=st.session_state.lat
    )
with col2:
    lon_input = st.number_input(
        "Lon (°E)", min_value=-180.0, max_value=180.0, step=0.001, format="%.3f", value=st.session_state.lon
    )

if lat_input != st.session_state.lat or lon_input != st.session_state.lon:
    st.session_state.lat, st.session_state.lon = lat_input, lon_input
    st.rerun()

st.sidebar.markdown("---")
DAYS = st.sidebar.slider("Forecast Lookahead Horizon (Days)", min_value=1, max_value=10, value=7)

# -------------------------------------------------------------------------------
# 4. DATA FETCHERS & HELPERS
# -------------------------------------------------------------------------------
FT_TO_METERS = 0.3048


@st.cache_data(show_spinner=False)
def get_location_name(lat: float, lon: float, current_city_label: str) -> str:
    if current_city_label != "Custom Location":
        return current_city_label
    try:
        geo_url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}&format=json&zoom=10"
        res = requests.get(geo_url, headers={"User-Agent": "FogForecastApp/1.0"}, timeout=3).json()
        if "display_name" in res:
            parts = res["display_name"].split(",")
            return f"{parts[0].strip()}, {parts[-1].strip()}"
    except Exception:
        pass
    return f"Custom Node ({lat:.3f}°N, {lon:.3f}°E)"


@st.cache_data(ttl=1800, show_spinner="Fetching ECMWF ensemble data from Open-Meteo...")
def fetch_ecmwf_ensemble_51(lat: float, lon: float, days: int = 10, model: str = "ecmwf_ifs025"):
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


    last_error = None
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=(10, 60))
            data = response.json()

            if response.status_code != 200 or "hourly" not in data:
                reason = data.get("reason", data.get("error", response.text))
                last_error = f"ECMWF IFS PBL API warning: {reason}"
                continue

            df_pbl = pd.DataFrame(data["hourly"])
            if "time" not in df_pbl.columns or "boundary_layer_height" not in df_pbl.columns:
                last_error = "PBL response did not contain time or boundary_layer_height"
                continue

            df_pbl["time"] = pd.to_datetime(df_pbl["time"])

            # Convert ft to meters if API unit is ft
            blh_unit = data.get("hourly_units", {}).get("boundary_layer_height", "m").lower()
            if blh_unit in ("ft", "feet"):
                df_pbl["boundary_layer_height"] = df_pbl["boundary_layer_height"] * FT_TO_METERS

            return df_pbl

        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)

    st.warning(f"Could not fetch ECMWF IFS PBL data after 3 attempts: {last_error}")
    return None

@st.cache_data(ttl=1800, show_spinner="Fetching PBL height from ECMWF IFS...")
def fetch_ecmwf_ifs_pbl(lat: float, lon: float, days: int = 10):
    """Fetches boundary_layer_height exclusively from the ecmwf_ifs model."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "models": "ecmwf_ifs",
        "hourly": ["boundary_layer_height"],
        "forecast_days": days,
        "timezone": "auto",
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        data = response.json()

        if response.status_code != 200 or "hourly" not in data:
            reason = data.get("reason", data.get("error", response.text))
            st.warning(f"ECMWF IFS PBL API warning: {reason}")
            return None

        df_pbl = pd.DataFrame(data["hourly"])
        if "time" not in df_pbl.columns or "boundary_layer_height" not in df_pbl.columns:
            return None

        df_pbl["time"] = pd.to_datetime(df_pbl["time"])

        # Convert ft to meters if API unit is ft
        blh_unit = data.get("hourly_units", {}).get("boundary_layer_height", "m").lower()
        if blh_unit in ("ft", "feet"):
            df_pbl["boundary_layer_height"] = df_pbl["boundary_layer_height"] * FT_TO_METERS

        return df_pbl

    except (requests.RequestException, ValueError) as exc:
        st.warning(f"Could not fetch ECMWF IFS PBL data: {exc}")
        return None


def get_member_cols(df: pd.DataFrame, variable: str) -> list:
    member_cols = sorted([col for col in df.columns if col.startswith(f"{variable}_member")])
    return member_cols or ([variable] if variable in df.columns else [])


def compute_ensemble_visibility(df_ens: pd.DataFrame) -> pd.DataFrame:
    """
    Derives hourly visibility (in meters, capped at 10,000 m) for each ECMWF ensemble
    member using dew-point spread, relative humidity, wind speed, and precipitation.
    """
    t_cols = get_member_cols(df_ens, "temperature_2m")
    td_cols = get_member_cols(df_ens, "dew_point_2m")
    rh_cols = get_member_cols(df_ens, "relative_humidity_2m")
    ws_cols = get_member_cols(df_ens, "wind_speed_10m")
    pr_cols = get_member_cols(df_ens, "precipitation")

    t_arr = df_ens[t_cols].to_numpy(dtype=float)
    td_arr = df_ens[td_cols].to_numpy(dtype=float)
    rh_arr = np.clip(df_ens[rh_cols].to_numpy(dtype=float), 1.0, 100.0)
    ws_ms = df_ens[ws_cols].to_numpy(dtype=float) / 3.6
    pr_arr = df_ens[pr_cols].to_numpy(dtype=float)

    # Dew-point depression (T - Td) in °C
    dp_spread = np.maximum(t_arr - td_arr, 0.0)

    # Meteorological visibility parameterization (meters)
    vis_m = 6000.0 * np.exp(-0.085 * np.maximum(rh_arr - 70.0, 0.0)) * (1.0 + 1.4 * dp_spread)

    # Turbulent mixing factor: stronger winds disperse radiation fog
    wind_factor = np.where(ws_ms > 2.5, 1.0 + 0.45 * (ws_ms - 2.5), 1.0)
    vis_m = vis_m * wind_factor

    # Rain washes out fog droplets
    rain_factor = np.where(pr_arr > 0.1, np.maximum(2500.0 / (1.0 + 0.3 * pr_arr), 1500.0), 0.0)
    vis_m = np.maximum(vis_m, rain_factor)

    # Clamp between 50 m and 10,000 m
    vis_m = np.clip(vis_m, 50.0, 10000.0)

    vis_cols = [col.replace("temperature_2m", "visibility") for col in t_cols]
    return pd.DataFrame(vis_m, columns=vis_cols, index=df_ens.index)


def render_fog_regime_summary(
    times: pd.Series,
    t_mean: pd.Series,
    td_mean: pd.Series,
    rh_mean: pd.Series,
    ws_mean: pd.Series,
    pr_mean: pd.Series,
    v_mean: pd.Series,
    df_pbl: pd.DataFrame | None,
):
    """Evaluates fog regime (Dense vs. Shallow), persistence duration, and renders an alert banner."""
    # Core fog conditions across ensemble mean
    is_fog = (
        (rh_mean > 95.0)
        & ((t_mean - td_mean) <= 0.8)
        & (ws_mean < 2.5)
        & (pr_mean < 0.1)
        & (v_mean < 1000.0)
    )

    # Align PBL height with ensemble timestamps if available
    if df_pbl is not None and not df_pbl.empty and "boundary_layer_height" in df_pbl.columns:
        pbl_aligned = (
            df_pbl.set_index("time")["boundary_layer_height"]
            .reindex(times)
            .reset_index(drop=True)
        )
        pbl_favorable = pbl_aligned.between(50.0, 300.0)
        is_dense = is_fog & (v_mean < 500.0) & pbl_favorable
    else:
        is_dense = is_fog & (v_mean < 500.0)

    # Marginal mist / haze check (RH > 90% and visibility < 2000 m)
    is_mist = (~is_fog) & (rh_mean > 90.0) & (v_mean < 2000.0)

    fog_hours = int(is_fog.sum())
    dense_hours = int(is_dense.sum())
    mist_hours = int(is_mist.sum())
    min_vis = float(v_mean.min())

    # Calculate longest continuous fog spell (persistence)
    if fog_hours > 0:
        spell_groups = (~is_fog).cumsum()
        longest_spell = int(is_fog.groupby(spell_groups).sum().max())
        first_fog_time = times[is_fog].iloc[0].strftime("%b %d %H:%M")
        peak_idx = v_mean[is_fog].idxmin()
        peak_time = times.loc[peak_idx].strftime("%b %d %H:%M")
    else:
        longest_spell = 0
        first_fog_time = "—"
        peak_time = times.loc[v_mean.idxmin()].strftime("%b %d %H:%M")

    # Render Colored Alert Banner
    if dense_hours >= 2:
        regime_label = "Dense / Deep Fog"
        st.error(
            f"🔴 **DENSE FOG ALERT ({dense_hours} hrs forecast):** Visibility drops to **{min_vis:.0f} m** "
            f"(peak around **{peak_time}**). Longest continuous fog spell: **{longest_spell} hrs** "
            f"(onset **{first_fog_time}**). Expect low-visibility travel hazards and delayed morning burn-off."
        )
    elif fog_hours > 0:
        regime_label = "Shallow / Ground Fog"
        st.warning(
            f"🟡 **SHALLOW FOG ADVISORY ({fog_hours} hrs forecast):** Patchy ground fog expected with minimum "
            f"visibility around **{min_vis:.0f} m** (onset **{first_fog_time}**, max spell **{longest_spell} hrs**). "
            "Likely to dissipate within 1–2 hours after sunrise."
        )
    elif mist_hours > 0:
        regime_label = "Mist / Haze Only"
        st.info(
            f"🔵 **MIST / HAZE NOTICE ({mist_hours} hrs):** High humidity (>90%) detected, but conditions remain "
            f"marginal for dense fog (minimum ensemble mean visibility: **{min_vis:.0f} m** around **{peak_time}**)."
        )
    else:
        regime_label = "No Significant Fog"
        st.success(
            f"🟢 **CLEAR / LOW FOG RISK:** No sustained fog episodes detected over the next {DAYS} days "
            f"(minimum ensemble mean visibility: **{min_vis:.0f} m**)."
        )

    # Render Summary Metric Strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dominant Fog Regime", regime_label)
    m2.metric("Total Fog Hours (<1000 m)", f"{fog_hours} hrs", f"Max spell: {longest_spell} hrs")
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


# -------------------------------------------------------------------------------
# 5. MAIN FOG ENSEMBLE FORECAST DISPLAY
# -------------------------------------------------------------------------------
location_name = get_location_name(st.session_state.lat, st.session_state.lon, selected_city)

st.subheader(f"🌫️ Ensemble Fog Forecast — {location_name}")
st.caption(
    f"Coordinates: `{st.session_state.lat:.3f}°N, {st.session_state.lon:.3f}°E` | "
    "Favorable fog conditions: RH >95%, T near dew point, wind <2.5 m/s, "
    "no rainfall, clear skies (<20% cloud cover), visibility <1000 m, and PBL height 50–300 m."
)

tab_ecmwf = st.tabs(["EU ECMWF_ENS"])[0]
models_config = {
    "ECMWF": {
        "api_id": "ecmwf_ifs025",
        "title": "ECMWF IFS Ensemble",
        "tab": tab_ecmwf,
    },
}

for model_key, config in models_config.items():
    with config["tab"]:
        with st.spinner(f"Aggregating ensemble members and generating {config['title']} charts for {location_name}..."):
            df_ens = fetch_ecmwf_ensemble_51(
                st.session_state.lat,
                st.session_state.lon,
                DAYS,
                config["api_id"],
            )
            df_pbl = fetch_ecmwf_ifs_pbl(
                st.session_state.lat,
                st.session_state.lon,
                DAYS,
            )

            if df_ens is not None and not df_ens.empty:
                try:
                    t_cols = get_member_cols(df_ens, "temperature_2m")
                    td_cols = get_member_cols(df_ens, "dew_point_2m")
                    rh_cols = get_member_cols(df_ens, "relative_humidity_2m")
                    pr_cols = get_member_cols(df_ens, "precipitation")
                    ws_cols = get_member_cols(df_ens, "wind_speed_10m")
                    cc_cols = get_member_cols(df_ens, "cloud_cover")

                    t_mean = df_ens[t_cols].mean(axis=1)
                    t_p10 = df_ens[t_cols].quantile(0.10, axis=1)
                    t_p90 = df_ens[t_cols].quantile(0.90, axis=1)

                    td_mean = df_ens[td_cols].mean(axis=1)

                    rh_mean = df_ens[rh_cols].mean(axis=1)
                    rh_p10 = df_ens[rh_cols].quantile(0.10, axis=1)
                    rh_p90 = df_ens[rh_cols].quantile(0.90, axis=1)

                    pr_mean = df_ens[pr_cols].mean(axis=1)

                    # Convert wind speed from km/h to m/s
                    ws_ms_df = df_ens[ws_cols] / 3.6
                    ws_mean = ws_ms_df.mean(axis=1)
                    ws_p10 = ws_ms_df.quantile(0.10, axis=1)
                    ws_p90 = ws_ms_df.quantile(0.90, axis=1)

                    # Total Cloud Cover (%)
                    cc_mean = df_ens[cc_cols].mean(axis=1)
                    cc_p10 = df_ens[cc_cols].quantile(0.10, axis=1)
                    cc_p90 = df_ens[cc_cols].quantile(0.90, axis=1)

                    # Derive 51-member visibility directly from ECMWF ensemble variables
                    vis_df = compute_ensemble_visibility(df_ens)
                    v_mean = vis_df.mean(axis=1)
                    v_p10 = vis_df.quantile(0.10, axis=1)
                    v_p90 = vis_df.quantile(0.90, axis=1)

                    # Render Colored Alert Banner & Fog Regime Metrics
                    render_fog_regime_summary(
                        times=df_ens["time"],
                        t_mean=t_mean,
                        td_mean=td_mean,
                        rh_mean=rh_mean,
                        ws_mean=ws_mean,
                        pr_mean=pr_mean,
                        v_mean=v_mean,
                        df_pbl=df_pbl,
                    )

                    # 1. Temperature & Dew Point
                    st.markdown("#### Temperature & Dew Point")
                    fig_temp, ax_temp = plt.subplots(figsize=(12, 4))
                    fig_temp.patch.set_alpha(0)
                    style_ax(ax_temp)
                    ax_temp.fill_between(
                        df_ens["time"], t_p10, t_p90,
                        color="#f97316", alpha=0.18, label="Temp P10–P90 Spread"
                    )
                    ax_temp.plot(
                        df_ens["time"], t_mean,
                        color="#f97316", linewidth=2.0, label="Ensemble Mean Temp (°C)"
                    )
                    ax_temp.plot(
                        df_ens["time"], td_mean,
                        color="#38bdf8", linewidth=1.5, linestyle=":", label="Mean Dew Point (°C)"
                    )
                    ax_temp.set_ylabel("Temperature (°C)", weight="bold")
                    ax_temp.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig_temp, clear_figure=True)
                    plt.close(fig_temp)

                    # 2. Relative Humidity
                    st.markdown("#### Relative Humidity")
                    fig_rh, ax_rh = plt.subplots(figsize=(12, 4))
                    fig_rh.patch.set_alpha(0)
                    style_ax(ax_rh)
                    ax_rh.fill_between(
                        df_ens["time"], rh_p10, rh_p90,
                        color="#10b981", alpha=0.18, label="RH P10–P90 Spread"
                    )
                    ax_rh.plot(
                        df_ens["time"], rh_mean,
                        color="#10b981", linewidth=2.0, label="Ensemble Mean RH (%)"
                    )
                    ax_rh.axhline(
                        95, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.75, label="Fog Threshold (95%)"
                    )
                    ax_rh.set_ylabel("Relative Humidity (%)", weight="bold")
                    ax_rh.set_ylim(0, 105)
                    ax_rh.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig_rh, clear_figure=True)
                    plt.close(fig_rh)

                    # 3. Precipitation
                    st.markdown("#### Precipitation")
                    fig_pr, ax_pr = plt.subplots(figsize=(12, 4))
                    fig_pr.patch.set_alpha(0)
                    style_ax(ax_pr)
                    for col in pr_cols:
                        ax_pr.plot(
                            df_ens["time"], df_ens[col],
                            color="#60a5fa", linewidth=0.5, alpha=0.15
                        )
                    ax_pr.bar(
                        df_ens["time"], pr_mean,
                        color="#2563eb", width=0.03, label="Ensemble Mean Rain (mm)"
                    )
                    ax_pr.set_ylabel("Precipitation (mm)", weight="bold")
                    ax_pr.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig_pr, clear_figure=True)
                    plt.close(fig_pr)

                    # 4. Wind Speed
                    st.markdown("#### Wind Velocity")
                    fig_ws, ax_ws = plt.subplots(figsize=(12, 4))
                    fig_ws.patch.set_alpha(0)
                    style_ax(ax_ws)
                    ax_ws.fill_between(
                        df_ens["time"], ws_p10, ws_p90,
                        color="#eab308", alpha=0.18, label="Wind P10–P90 Spread"
                    )
                    ax_ws.plot(
                        df_ens["time"], ws_mean,
                        color="#eab308", linewidth=1.8, label="Ensemble Mean Wind (m/s)"
                    )
                    ax_ws.axhline(
                        2.5, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.75, label="Fog Max Wind (2.5 m/s)"
                    )
                    ax_ws.set_ylabel("Wind Velocity (m/s)", weight="bold")
                    ax_ws.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig_ws, clear_figure=True)
                    plt.close(fig_ws)

                    # 5. Total Cloud Cover (51-Member ECMWF Ensemble)
                    st.markdown("#### Total Cloud Cover")
                    fig_cc, ax_cc = plt.subplots(figsize=(12, 4))
                    fig_cc.patch.set_alpha(0)
                    style_ax(ax_cc)
                    ax_cc.fill_between(
                        df_ens["time"], cc_p10, cc_p90,
                        color="#94a3b8", alpha=0.22, label="Cloud Cover P10–P90 Spread"
                    )
                    ax_cc.plot(
                        df_ens["time"], cc_mean,
                        color="#e2e8f0", linewidth=2.0, label="Ensemble Mean Cloud Cover (%)"
                    )
                    ax_cc.axhline(
                        20, color="#10b981", linestyle="--", linewidth=1.0, alpha=0.75,
                        label="Clear-Sky Radiative Cooling Threshold (<20%)"
                    )
                    ax_cc.set_ylabel("Cloud Cover (%)", weight="bold")
                    ax_cc.set_ylim(0, 105)
                    ax_cc.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig_cc, clear_figure=True)
                    plt.close(fig_cc)

                    # 6. Visibility (51-Member ECMWF Ensemble Derived)
                    st.markdown("#### Visibility")
                    fig_vis, ax_vis = plt.subplots(figsize=(12, 4))
                    fig_vis.patch.set_alpha(0)
                    style_ax(ax_vis)
                    ax_vis.fill_between(
                        df_ens["time"], v_p10, v_p90,
                        color="#38bdf8", alpha=0.18, label="Visibility P10–P90 Spread"
                    )
                    ax_vis.plot(
                        df_ens["time"], v_mean,
                        color="#38bdf8", linewidth=2.0, label="Ensemble Mean Visibility (m)"
                    )
                    ax_vis.axhspan(0, 1000, color="#ef4444", alpha=0.10, label="Dense Fog Zone (<1000 m)")
                    ax_vis.axhline(
                        1000, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.75,
                        label="Fog Visibility Threshold (1000 m)"
                    )
                    ax_vis.set_ylabel("Visibility (m)", weight="bold")
                    ax_vis.set_ylim(0, 10000)
                    ax_vis.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig_vis, clear_figure=True)
                    plt.close(fig_vis)

                    # 7. Planetary Boundary Layer (PBL) Height from ecmwf_ifs
                    st.markdown("#### Planetary Boundary Layer (PBL) Height — ECMWF IFS")
                    if df_pbl is not None and not df_pbl.empty and df_pbl["boundary_layer_height"].notna().any():
                        fig_pbl, ax_pbl = plt.subplots(figsize=(12, 4))
                        fig_pbl.patch.set_alpha(0)
                        style_ax(ax_pbl)
                        ax_pbl.plot(
                            df_pbl["time"], df_pbl["boundary_layer_height"],
                            color="#a855f7", linewidth=2.0, label="ECMWF IFS PBL Height (m)"
                        )
                        ax_pbl.axhspan(
                            50, 300, color="#10b981", alpha=0.14,
                            label="Favorable Fog PBL (50–300 m)"
                        )
                        ax_pbl.axhline(50, color="#10b981", linestyle="--", linewidth=1.0, alpha=0.75)
                        ax_pbl.axhline(300, color="#10b981", linestyle="--", linewidth=1.0, alpha=0.75)
                        ax_pbl.set_ylabel("PBL Height (m)", weight="bold")
                        ax_pbl.set_ylim(bottom=0)
                        ax_pbl.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                        plt.tight_layout()
                        st.pyplot(fig_pbl, clear_figure=True)
                        plt.close(fig_pbl)
                    else:
                        st.info("PBL height data was not returned by ecmwf_ifs for this location/horizon.")

                except Exception as plot_err:
                    st.error(f"Failed to assemble the {config['title']} time-series charts: {str(plot_err)}")
            else:
                st.error(f"Unable to compile {config['title']} timeline matrices from ensemble API.")
