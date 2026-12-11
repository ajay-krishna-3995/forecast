import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import openmeteo_requests
import pandas as pd
import requests
import requests_cache
import streamlit as st
import yaml
from openmeteo_sdk.Aggregation import Aggregation
from openmeteo_sdk.Variable import Variable
from retry_requests import retry

# PAGE CONFIG — MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="ECMWF Seasonal Forecast Meteogram",
    page_icon="🌦️",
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
    "Berlin": [52.520, 13.410],
    "Custom Location": None,
}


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
first_city = "Amritsar" if "Amritsar" in valid_initial_cities else valid_initial_cities[0]
default_lat, default_lon = MAJOR_CITIES.get(first_city, [31.634, 74.872])

if "lat" not in st.session_state:
    st.session_state.lat = float(default_lat)
if "lon" not in st.session_state:
    st.session_state.lon = float(default_lon)


def find_matched_city(lat: float, lon: float) -> str:
    for city, coords in MAJOR_CITIES.items():
        if coords and round(coords[0], 3) == round(lat, 3) and round(coords[1], 3) == round(lon, 3):
            return city
    return "Custom Location"


@st.cache_data(show_spinner=False)
def get_location_name(lat: float, lon: float, city_label: str) -> str:
    if city_label != "Custom Location":
        return city_label
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "format": "json", "zoom": 10},
            headers={"User-Agent": "SeasonalMeteogramApp/1.0"},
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


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ecmwf_seasonal(lat: float, lon: float, forecast_days: int = 92):
    """Fetch ECMWF Seasonal Seamless ensemble hourly & daily data via Open-Meteo SDK."""
    try:
        cache_session = requests_cache.CachedSession(".cache", expire_after=3600)
        retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
        openmeteo = openmeteo_requests.Client(session=retry_session)

        url = "https://seasonal-api.open-meteo.com/v1/seasonal"
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": ["temperature_2m_max", "temperature_2m_min"],
            "hourly": ["temperature_2m", "precipitation", "wind_speed_10m", "cloud_cover"],
            "models": "ecmwf_seasonal_seamless",
            "forecast_days": forecast_days,
            "timezone": "auto",
        }
        responses = openmeteo.weather_api(url, params=params)
        response = responses[0]
        utc_offset = pd.Timedelta(seconds=response.UtcOffsetSeconds())

        # --- Process Hourly Ensemble Members ---
        hourly = response.Hourly()
        hourly_variables = [hourly.Variables(i) for i in range(hourly.VariablesLength())]

        hourly_time = (
            pd.date_range(
                start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                freq=pd.Timedelta(seconds=hourly.Interval()),
                inclusive="left",
            )
            + utc_offset
        ).tz_localize(None)

        hourly_data = {"time": hourly_time}

        for var in filter(
            lambda x: x.Variable() == Variable.temperature and x.Altitude() == 2,
            hourly_variables,
        ):
            hourly_data[f"temperature_2m_member{var.EnsembleMember()}"] = var.ValuesAsNumpy()

        for var in filter(lambda x: x.Variable() == Variable.precipitation, hourly_variables):
            hourly_data[f"precipitation_member{var.EnsembleMember()}"] = var.ValuesAsNumpy()

        for var in filter(
            lambda x: x.Variable() == Variable.wind_speed and x.Altitude() == 10,
            hourly_variables,
        ):
            hourly_data[f"wind_speed_10m_member{var.EnsembleMember()}"] = var.ValuesAsNumpy()

        for var in filter(lambda x: x.Variable() == Variable.cloud_cover, hourly_variables):
            hourly_data[f"cloud_cover_member{var.EnsembleMember()}"] = var.ValuesAsNumpy()

        hourly_df = pd.DataFrame(data=hourly_data)

        # --- Process Daily Ensemble Members ---
        daily = response.Daily()
        daily_variables = [daily.Variables(i) for i in range(daily.VariablesLength())]

        daily_time = (
            pd.date_range(
                start=pd.to_datetime(daily.Time(), unit="s", utc=True),
                end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
                freq=pd.Timedelta(seconds=daily.Interval()),
                inclusive="left",
            )
            + utc_offset
        ).tz_localize(None)

        daily_data = {"time": daily_time}

        for var in filter(
            lambda x: x.Variable() == Variable.temperature
            and x.Altitude() == 2
            and x.Aggregation() == Aggregation.maximum,
            daily_variables,
        ):
            daily_data[f"temperature_2m_max_member{var.EnsembleMember()}"] = var.ValuesAsNumpy()

        for var in filter(
            lambda x: x.Variable() == Variable.temperature
            and x.Altitude() == 2
            and x.Aggregation() == Aggregation.minimum,
            daily_variables,
        ):
            daily_data[f"temperature_2m_min_member{var.EnsembleMember()}"] = var.ValuesAsNumpy()

        daily_df = pd.DataFrame(data=daily_data)

        # Derive daily precipitation totals per ensemble member from hourly precipitation
        pr_cols = get_member_cols(hourly_df, "precipitation")
        if pr_cols:
            daily_pr = (
                hourly_df.set_index("time")[pr_cols]
                .resample("1D")
                .sum()
                .rename(columns=lambda c: c.replace("precipitation", "precipitation_sum"))
                .reset_index()
            )
            daily_df = pd.merge(daily_df, daily_pr, on="time", how="left")

        meta = {
            "lat": response.Latitude(),
            "lon": response.Longitude(),
            "elevation": response.Elevation(),
        }
        return hourly_df, daily_df, meta, None

    except Exception as exc:
        return None, None, None, str(exc)

def style_ax(ax):
    ax.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors="white", which="both", labelsize=10)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.grid(True, color="white", alpha=0.1, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    for spine in ax.spines.values():
        spine.set_edgecolor("white")
        spine.set_alpha(0.3)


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
FORECAST_DAYS = st.sidebar.slider("Seasonal Horizon (Days)", 15, 92, 92)


# ================= MAIN DASHBOARD =================
location_name = get_location_name(st.session_state.lat, st.session_state.lon, selected_city)
st.subheader(f"🌦️ ECMWF Seasonal Seamless Meteogram — {location_name}")

with st.spinner(f"Fetching {FORECAST_DAYS}-day seasonal ensemble forecast for {location_name}..."):
    hourly_df, daily_df, meta, api_err = fetch_ecmwf_seasonal(
        st.session_state.lat, st.session_state.lon, forecast_days=FORECAST_DAYS
    )

if hourly_df is None or daily_df is None or hourly_df.empty:
    st.error(f"Unable to fetch ECMWF Seasonal Seamless data: {api_err}")
else:
    try:
        # Hourly member columns
        t_cols = get_member_cols(hourly_df, "temperature_2m")
        pr_cols = get_member_cols(hourly_df, "precipitation")
        ws_cols = get_member_cols(hourly_df, "wind_speed_10m")
        cc_cols = get_member_cols(hourly_df, "cloud_cover")

        # Daily member columns
        tmax_cols = get_member_cols(daily_df, "temperature_2m_max")
        tmin_cols = get_member_cols(daily_df, "temperature_2m_min")
        dpr_cols = get_member_cols(daily_df, "precipitation_sum")

        # Hourly statistics
        t_mean = hourly_df[t_cols].mean(axis=1)
        t_p10 = hourly_df[t_cols].quantile(0.10, axis=1)
        t_p90 = hourly_df[t_cols].quantile(0.90, axis=1)

        pr_mean = hourly_df[pr_cols].mean(axis=1)

        ws_df = hourly_df[ws_cols] / 3.6  # km/h -> m/s
        ws_mean = ws_df.mean(axis=1)
        ws_p10 = ws_df.quantile(0.10, axis=1)
        ws_p90 = ws_df.quantile(0.90, axis=1)

        cc_mean = hourly_df[cc_cols].mean(axis=1)
        cc_p10 = hourly_df[cc_cols].quantile(0.10, axis=1)
        cc_p90 = hourly_df[cc_cols].quantile(0.90, axis=1)

        # Daily statistics
        tmax_mean = daily_df[tmax_cols].mean(axis=1)
        tmax_p10 = daily_df[tmax_cols].quantile(0.10, axis=1)
        tmax_p90 = daily_df[tmax_cols].quantile(0.90, axis=1)

        tmin_mean = daily_df[tmin_cols].mean(axis=1)
        tmin_p10 = daily_df[tmin_cols].quantile(0.10, axis=1)
        tmin_p90 = daily_df[tmin_cols].quantile(0.90, axis=1)

        dpr_mean = daily_df[dpr_cols].mean(axis=1)
        dpr_p90 = daily_df[dpr_cols].quantile(0.90, axis=1)

        st.caption(
            f"Coordinates: `{meta['lat']:.3f}°N, {meta['lon']:.3f}°E` | "
            f"Elevation: `{meta['elevation']:.0f} m asl` | "
            f"Ensemble Members: `{len(t_cols)}` | "
            f"Range: `{daily_df['time'].iloc[0].strftime('%b %d')} – {daily_df['time'].iloc[-1].strftime('%b %d, %Y')}`"
        )

        # Summary KPIs
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Seasonal Mean Temp", f"{t_mean.mean():.1f} °C", f"Range: {tmin_mean.min():.1f} to {tmax_mean.max():.1f} °C")
        m2.metric("Cumulative Rain (Mean)", f"{dpr_mean.sum():.1f} mm", f"Peak Daily: {dpr_mean.max():.1f} mm")
        m3.metric("Mean Wind Speed", f"{ws_mean.mean():.2f} m/s", f"Peak P90: {ws_p90.max():.2f} m/s")
        m4.metric("Mean Cloud Cover", f"{cc_mean.mean():.1f} %", f"P10–P90 Avg Spread: {(cc_p90 - cc_p10).mean():.0f}%")
        st.markdown("---")

        # 1. Daily Max & Min Temperature
        st.markdown("#### Daily Max & Min Temperature (2m)")
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_alpha(0)
        style_ax(ax)
        ax.fill_between(daily_df["time"], tmax_p10, tmax_p90, color="#f97316", alpha=0.18, label="Tmax P10–P90")
        ax.plot(daily_df["time"], tmax_mean, color="#f97316", linewidth=2, label="Mean Daily Max (°C)")
        ax.fill_between(daily_df["time"], tmin_p10, tmin_p90, color="#38bdf8", alpha=0.18, label="Tmin P10–P90")
        ax.plot(daily_df["time"], tmin_mean, color="#38bdf8", linewidth=2, label="Mean Daily Min (°C)")
        ax.set_ylabel("Temperature (°C)", weight="bold")
        ax.legend(loc="upper right", framealpha=0.1, labelcolor="white", ncol=2)
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

        # 2. Hourly Temperature
        st.markdown("#### Hourly Temperature (2m)")
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_alpha(0)
        style_ax(ax)
        ax.fill_between(hourly_df["time"], t_p10, t_p90, color="#f97316", alpha=0.18, label="Temp P10–P90")
        ax.plot(hourly_df["time"], t_mean, color="#f97316", linewidth=1.8, label="Mean Temperature (°C)")
        ax.set_ylabel("Temperature (°C)", weight="bold")
        ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

        # 3. Daily Precipitation Sum
        st.markdown("#### Daily Precipitation Sum")
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_alpha(0)
        style_ax(ax)
        ax.bar(daily_df["time"], dpr_mean, color="#2563eb", width=0.65, alpha=0.85, label="Mean Daily Rain (mm)")
        ax.plot(daily_df["time"], dpr_p90, color="#93c5fd", linewidth=1.3, linestyle="--", label="P90 Wet Scenario (mm)")
        ax.set_ylabel("Precipitation (mm/day)", weight="bold")
        ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

        # 4. Hourly Precipitation
        st.markdown("#### Hourly Precipitation")
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_alpha(0)
        style_ax(ax)
        for col in pr_cols:
            ax.plot(hourly_df["time"], hourly_df[col], color="#60a5fa", linewidth=0.4, alpha=0.12)
        ax.plot(hourly_df["time"], pr_mean, color="#2563eb", linewidth=1.6, label="Ensemble Mean Rain (mm)")
        ax.set_ylabel("Precipitation (mm)", weight="bold")
        ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

        # 5. Hourly Wind Speed (10m)
        st.markdown("#### Wind Speed (10m)")
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_alpha(0)
        style_ax(ax)
        ax.fill_between(hourly_df["time"], ws_p10, ws_p90, color="#eab308", alpha=0.18, label="Wind P10–P90")
        ax.plot(hourly_df["time"], ws_mean, color="#eab308", linewidth=1.8, label="Mean Wind Speed (m/s)")
        ax.set_ylabel("Wind Speed (m/s)", weight="bold")
        ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

        # 6. Hourly Cloud Cover
        st.markdown("#### Total Cloud Cover")
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_alpha(0)
        style_ax(ax)
        ax.fill_between(hourly_df["time"], cc_p10, cc_p90, color="#94a3b8", alpha=0.22, label="Cloud Cover P10–P90")
        ax.plot(hourly_df["time"], cc_mean, color="#e2e8f0", linewidth=1.8, label="Mean Cloud Cover (%)")
        ax.set_ylabel("Cloud Cover (%)", weight="bold")
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

    except Exception as plot_err:
        st.error(f"Failed to assemble seasonal meteogram charts: {plot_err}")
