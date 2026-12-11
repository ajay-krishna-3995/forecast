import os

import openmeteo_requests
import pandas as pd
import plotly.graph_objects as go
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


# ================= INTERACTIVE PLOTLY HELPERS =================
def hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def add_ensemble_band(
    fig: go.Figure,
    x: pd.Series,
    mean: pd.Series,
    p10: pd.Series,
    p90: pd.Series,
    name: str,
    unit: str,
    color: str,
    fill_alpha: float = 0.18,
):
    """Add P10-P90 shaded ensemble spread and mean line to a Plotly figure."""
    fig.add_trace(
        go.Scatter(
            x=x,
            y=p90,
            mode="lines",
            line=dict(width=0),
            name=f"{name} P90",
            hovertemplate=f"P90: %{{y:.2f}} {unit}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=p10,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=hex_to_rgba(color, fill_alpha),
            name=f"{name} P10–P90",
            hovertemplate=f"P10: %{{y:.2f}} {unit}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=mean,
            mode="lines",
            line=dict(color=color, width=2.2),
            name=f"{name} Mean ({unit})",
            hovertemplate=f"<b>Mean: %{{y:.2f}} {unit}</b><extra></extra>",
        )
    )


def apply_meteogram_layout(
    fig: go.Figure,
    y_title: str,
    y_range: list | None = None,
    show_rangeslider: bool = True,
    is_hourly: bool = True,
):
    hover_fmt = "%a, %b %d %Y • %H:%M" if is_hourly else "%a, %b %d, %Y"
    xaxis_cfg = dict(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.08)",
        hoverformat=hover_fmt,
        rangeselector=dict(
            buttons=[
                dict(count=7, label="7d", step="day", stepmode="backward"),
                dict(count=14, label="14d", step="day", stepmode="backward"),
                dict(count=30, label="30d", step="day", stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor="rgba(30, 41, 59, 0.8)",
            activecolor="#2563eb",
            font=dict(color="white", size=11),
        ),
    )
    if show_rangeslider:
        xaxis_cfg["rangeslider"] = dict(visible=True, thickness=0.06, bgcolor="rgba(255,255,255,0.03)")

    fig.update_layout(
        height=390 if show_rangeslider else 330,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="rgba(15, 23, 42, 0.92)", font_color="white", font_size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="white", size=11),
        ),
        xaxis=xaxis_cfg,
        yaxis=dict(
            title=dict(text=y_title, font=dict(color="white", size=12)),
            tickfont=dict(color="white"),
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
            range=y_range,
            fixedrange=False,
        ),
    )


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
st.sidebar.caption("💡 Hover any chart for unified ensemble values, drag to zoom, or use the range slider below each plot.")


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
        pr_p90 = hourly_df[pr_cols].quantile(0.90, axis=1)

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
        fig_daily_t = go.Figure()
        add_ensemble_band(fig_daily_t, daily_df["time"], tmax_mean, tmax_p10, tmax_p90, "Daily Max", "°C", "#f97316")
        add_ensemble_band(fig_daily_t, daily_df["time"], tmin_mean, tmin_p10, tmin_p90, "Daily Min", "°C", "#38bdf8")
        apply_meteogram_layout(fig_daily_t, "Temperature (°C)", is_hourly=False)
        st.plotly_chart(fig_daily_t, use_container_width=True)

        # 2. Hourly Temperature
        st.markdown("#### Hourly Temperature (2m)")
        fig_hr_t = go.Figure()
        add_ensemble_band(fig_hr_t, hourly_df["time"], t_mean, t_p10, t_p90, "Temp", "°C", "#f97316")
        apply_meteogram_layout(fig_hr_t, "Temperature (°C)", is_hourly=True)
        st.plotly_chart(fig_hr_t, use_container_width=True)

        # 3. Daily Precipitation Sum
        st.markdown("#### Daily Precipitation Sum")
        fig_daily_pr = go.Figure()
        fig_daily_pr.add_trace(
            go.Bar(
                x=daily_df["time"],
                y=dpr_mean,
                name="Mean Daily Rain (mm)",
                marker_color="#2563eb",
                opacity=0.88,
                hovertemplate="<b>Mean Rain: %{y:.2f} mm</b><extra></extra>",
            )
        )
        fig_daily_pr.add_trace(
            go.Scatter(
                x=daily_df["time"],
                y=dpr_p90,
                mode="lines",
                line=dict(color="#93c5fd", width=1.6, dash="dash"),
                name="P90 Wet Scenario (mm)",
                hovertemplate="P90 Rain: %{y:.2f} mm<extra></extra>",
            )
        )
        apply_meteogram_layout(fig_daily_pr, "Precipitation (mm/day)", is_hourly=False)
        st.plotly_chart(fig_daily_pr, use_container_width=True)

        # 4. Hourly Precipitation
        st.markdown("#### Hourly Precipitation")
        fig_hr_pr = go.Figure()
        fig_hr_pr.add_trace(
            go.Scatter(
                x=hourly_df["time"],
                y=pr_p90,
                mode="lines",
                line=dict(color="#93c5fd", width=1.2, dash="dot"),
                fill="tozeroy",
                fillcolor="rgba(96, 165, 250, 0.14)",
                name="P90 Rain (mm/hr)",
                hovertemplate="P90: %{y:.2f} mm<extra></extra>",
            )
        )
        fig_hr_pr.add_trace(
            go.Scatter(
                x=hourly_df["time"],
                y=pr_mean,
                mode="lines",
                line=dict(color="#2563eb", width=2),
                name="Mean Rain (mm/hr)",
                hovertemplate="<b>Mean: %{y:.2f} mm</b><extra></extra>",
            )
        )
        apply_meteogram_layout(fig_hr_pr, "Precipitation (mm)", is_hourly=True)
        st.plotly_chart(fig_hr_pr, use_container_width=True)

        # 5. Hourly Wind Speed (10m)
        st.markdown("#### Wind Speed (10m)")
        fig_ws = go.Figure()
        add_ensemble_band(fig_ws, hourly_df["time"], ws_mean, ws_p10, ws_p90, "Wind", "m/s", "#eab308")
        apply_meteogram_layout(fig_ws, "Wind Speed (m/s)", is_hourly=True)
        st.plotly_chart(fig_ws, use_container_width=True)

        # 6. Hourly Cloud Cover
        st.markdown("#### Total Cloud Cover")
        fig_cc = go.Figure()
        add_ensemble_band(fig_cc, hourly_df["time"], cc_mean, cc_p10, cc_p90, "Cloud Cover", "%", "#cbd5e1", fill_alpha=0.22)
        apply_meteogram_layout(fig_cc, "Cloud Cover (%)", y_range=[0, 105], is_hourly=True)
        st.plotly_chart(fig_cc, use_container_width=True)

        # 7. Interactive Single-Day Drill-Down Inspector
        st.markdown("---")
        st.markdown("### 🔍 Single-Day Hourly Inspector")
        available_dates = daily_df["time"].dt.date.tolist()
        chosen_date = st.select_slider(
            "Select a specific day to inspect its 24-hour ensemble breakdown:",
            options=available_dates,
            value=available_dates[0],
            format_func=lambda d: d.strftime("%a, %d %b %Y"),
        )

        day_mask = hourly_df["time"].dt.date == chosen_date
        day_hourly = hourly_df.loc[day_mask]

        if not day_hourly.empty:
            d_t_mean = t_mean.loc[day_mask]
            d_t_p10 = t_p10.loc[day_mask]
            d_t_p90 = t_p90.loc[day_mask]

            d_pr_mean = pr_mean.loc[day_mask]
            d_ws_mean = ws_mean.loc[day_mask]
            d_ws_p10 = ws_p10.loc[day_mask]
            d_ws_p90 = ws_p90.loc[day_mask]

            d_cc_mean = cc_mean.loc[day_mask]
            d_cc_p10 = cc_p10.loc[day_mask]
            d_cc_p90 = cc_p90.loc[day_mask]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Day Min / Max Temp", f"{d_t_mean.min():.1f}° / {d_t_mean.max():.1f}°C")
            c2.metric("Day Total Rain (Mean)", f"{d_pr_mean.sum():.2f} mm")
            c3.metric("Day Mean Wind", f"{d_ws_mean.mean():.2f} m/s", f"Max: {d_ws_mean.max():.2f} m/s")
            c4.metric("Day Mean Cloud Cover", f"{d_cc_mean.mean():.0f} %")

            col_left, col_right = st.columns(2)
            with col_left:
                fig_d1 = go.Figure()
                add_ensemble_band(fig_d1, day_hourly["time"], d_t_mean, d_t_p10, d_t_p90, "Temp", "°C", "#f97316")
                fig_d1.add_trace(
                    go.Bar(
                        x=day_hourly["time"],
                        y=d_pr_mean,
                        name="Rain Mean (mm)",
                        marker_color="#2563eb",
                        opacity=0.75,
                        yaxis="y2",
                        hovertemplate="Rain: %{y:.2f} mm<extra></extra>",
                    )
                )
                apply_meteogram_layout(fig_d1, "Temp (°C)", show_rangeslider=False, is_hourly=True)
                fig_d1.update_layout(
                    title=dict(text="Hourly Temperature & Rain", font=dict(color="white", size=14)),
                    xaxis=dict(rangeselector=None, tickformat="%H:%M"),
                    yaxis2=dict(
                        title=dict(text="Rain (mm)", font=dict(color="#60a5fa", size=12)),
                        tickfont=dict(color="#60a5fa"),
                        overlaying="y",
                        side="right",
                        showgrid=False,
                        rangemode="tozero",
                    ),
                )
                st.plotly_chart(fig_d1, use_container_width=True)

            with col_right:
                fig_d2 = go.Figure()
                add_ensemble_band(fig_d2, day_hourly["time"], d_ws_mean, d_ws_p10, d_ws_p90, "Wind", "m/s", "#eab308")
                add_ensemble_band(fig_d2, day_hourly["time"], d_cc_mean, d_cc_p10, d_cc_p90, "Cloud", "%", "#cbd5e1")
                apply_meteogram_layout(fig_d2, "Wind (m/s) & Cloud (%)", show_rangeslider=False, is_hourly=True)
                fig_d2.update_layout(
                    title=dict(text="Hourly Wind Speed & Cloud Cover", font=dict(color="white", size=14)),
                    xaxis=dict(rangeselector=None, tickformat="%H:%M"),
                )
                st.plotly_chart(fig_d2, use_container_width=True)

    except Exception as plot_err:
        st.error(f"Failed to assemble seasonal meteogram charts: {plot_err}")
