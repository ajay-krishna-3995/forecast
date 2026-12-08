import io
import json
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

# Embedded True-Forecast model (no observation lag) from amritsar_forecast_logreg_weights.json
AMRITSAR_EMBEDDED_MODEL = {
    "station": "Amritsar (42071)",
    "lat": 31.634,
    "lon": 74.872,
    "mode": "true_forecast_no_obs_lag",
    "utc_slots": [3, 6, 9, 12, 15, 18, 21],
    "seasons_trained": [
        "2016-2017", "2017-2018", "2018-2019", "2019-2020", "2020-2021",
        "2021-2022", "2022-2023", "2023-2024", "2024-2025", "2025-2026",
    ],
    "tuned_C": 0.2,
    "optimal_threshold": 0.375,
    "oof_roc_auc": 0.8652,
    "oof_brier_skill_score_pct": 25.76,
    "features": [
        "dew_point_2m",
        "era5_ttd",
        "era5_wind_u",
        "era5_wind_v",
        "pressure_msl",
        "era5_p_tend_3h",
        "era5_rain_3h",
        "era5_cool_6h",
        "cloud_cover",
        "era5_near_sat_exp",
        "era5_calm_exp",
        "era5_sat_x_calm",
        "hour_sin",
        "hour_cos",
        "climo_logodds",
    ],
    "raw_weights": [
        -0.052261,
        -0.485367,
        0.071426,
        0.231512,
        -0.028515,
        -0.145672,
        -0.35387,
        -0.136915,
        -0.001225,
        2.089903,
        2.518688,
        -1.863177,
        0.187272,
        -0.609082,
        0.534347,
    ],
    "raw_intercept": 30.535068,
    "climo_month_hour_rates": {
        "01_03": 0.8202, "01_06": 0.5926, "01_09": 0.3932, "01_12": 0.3970,
        "01_15": 0.4514, "01_18": 0.5327, "01_21": 0.6670,
        "02_03": 0.5857, "02_06": 0.2429, "02_09": 0.1026, "02_12": 0.0981,
        "02_15": 0.1300, "02_18": 0.2180, "02_21": 0.3557,
        "11_03": 0.8133, "11_06": 0.3399, "11_09": 0.1172, "11_12": 0.1336,
        "11_15": 0.2110, "11_18": 0.3399, "11_21": 0.5488,
        "12_03": 0.8812, "12_06": 0.6090, "12_09": 0.3475, "12_12": 0.3453,
        "12_15": 0.4571, "12_18": 0.5919, "12_21": 0.7337,
    },
}


@st.cache_data
def load_amritsar_model(json_path: str = "amritsar_forecast_logreg_weights.json") -> dict:
    candidate_paths = [
        json_path,
        os.path.join(os.path.dirname(__file__), json_path) if "__file__" in globals() else json_path,
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("mode") == "true_forecast_no_obs_lag":
                return data
    return AMRITSAR_EMBEDDED_MODEL


AMRITSAR_MODEL = load_amritsar_model()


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
first_city = "Amritsar" if "Amritsar" in valid_initial_cities else (valid_initial_cities[0] if valid_initial_cities else "Mumbai")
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
        col for col in df.columns
        if col == variable or col.startswith(f"{variable}_member")
    )


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ecmwf_ensemble_51(lat: float, lon: float, days: int = 10, model: str = "ecmwf_ifs025"):
    """Fetch ensemble forecast variables including MSLP & wind direction."""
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
    """Fetch PBL height separately so failure never blocks ensemble forecasts."""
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


@st.cache_data(ttl=1800, show_spinner="Fetching last 14 days of ECMWF data for verification...")
def fetch_ecmwf_verification_data(lat: float, lon: float, lookback_days: int = 14):
    """
    Fetches the last `lookback_days` of hourly ECMWF data in UTC for Amritsar verification:
      1. Tries Open-Meteo Previous Runs API (`ecmwf_ifs025` archived NWP forecasts).
      2. Falls back to Open-Meteo Archive API (`era5` reanalysis) if needed.
    """
    end_dt = pd.Timestamp.utcnow().tz_localize(None).floor("h")
    start_dt = end_dt - pd.Timedelta(days=lookback_days)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    hourly_vars = [
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "precipitation",
        "pressure_msl",
        "wind_speed_10m",
        "wind_direction_10m",
        "cloud_cover",
    ]

    sources = [
        ("ECMWF IFS Archived Forecasts (Previous Runs)", "https://previous-runs-api.open-meteo.com/v1/forecast", "ecmwf_ifs025"),
        ("ECMWF ERA5 Reanalysis Archive", "https://archive-api.open-meteo.com/v1/archive", "era5"),
    ]

    last_err = "Unknown error"
    for source_label, url, model_name in sources:
        try:
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": start_str,
                "end_date": end_str,
                "models": model_name,
                "hourly": ",".join(hourly_vars),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            }
            resp = requests.get(url, params=params, timeout=45)
            data = resp.json()
            if resp.status_code == 200 and isinstance(data.get("hourly"), dict):
                df_ver = pd.DataFrame(data["hourly"])
                df_ver["time_utc"] = pd.to_datetime(df_ver["time"])
                df_ver = (
                    df_ver.drop(columns=["time"])
                    .dropna(subset=["temperature_2m", "dew_point_2m", "pressure_msl"])
                    .drop_duplicates(subset=["time_utc"])
                    .sort_values("time_utc")
                    .reset_index(drop=True)
                )
                df_ver = df_ver[df_ver["time_utc"] <= end_dt].reset_index(drop=True)
                if len(df_ver) >= 48:
                    return df_ver, source_label, None
            last_err = data.get("reason", data.get("error", f"HTTP {resp.status_code}"))
        except Exception as exc:
            last_err = str(exc)

    return None, None, last_err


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
    vis_m *= np.where(p_arr >= 1018.0, 0.88, 1.0)

    wind_factor = np.where(ws_ms > 2.5, 1.0 + 0.45 * (ws_ms - 2.5), 1.0)
    vis_m *= wind_factor

    rain_factor = np.where(pr_arr > 0.1, np.maximum(2500.0 / (1.0 + 0.3 * pr_arr), 1500.0), 0.0)
    vis_m = np.maximum(vis_m, rain_factor)
    vis_m = np.clip(vis_m, 50.0, 10000.0)

    vis_cols = [column.replace("temperature_2m", "visibility") for column in t_cols]
    return pd.DataFrame(vis_m, columns=vis_cols, index=df.index)


def _lookup_climo_logodds(time_utc: pd.Series, rates_map: dict) -> np.ndarray:
    """
    Looks up (Month, Hour_UTC) climatological log-odds from the trained JSON table,
    linearly interpolating intermediate UTC hours between 3-hourly synoptic slots.
    """
    utc_slots = [3, 6, 9, 12, 15, 18, 21]
    rates = np.empty(len(time_utc), dtype=float)

    for i, ts in enumerate(time_utc):
        month = int(ts.month)
        hr = int(ts.hour)
        if month not in (11, 12, 1, 2):
            rates[i] = 0.08
            continue

        key = f"{month:02d}_{hr:02d}"
        if key in rates_map:
            rates[i] = float(rates_map[key])
        else:
            lower_slots = [s for s in utc_slots if s < hr]
            upper_slots = [s for s in utc_slots if s > hr]
            s_lo = lower_slots[-1] if lower_slots else 21
            s_hi = upper_slots[0] if upper_slots else 3
            r_lo = float(rates_map.get(f"{month:02d}_{s_lo:02d}", 0.35))
            r_hi = float(rates_map.get(f"{month:02d}_{s_hi:02d}", 0.35))
            span = (s_hi - s_lo) % 24 or 6
            dist = (hr - s_lo) % 24
            rates[i] = r_lo + (r_hi - r_lo) * (dist / span)

    clipped = np.clip(rates, 0.01, 0.99)
    return np.log(clipped / (1.0 - clipped))


def compute_amritsar_ml_probabilities(df: pd.DataFrame, model_cfg: dict) -> pd.DataFrame:
    """
    Vectorized true-forecast inference across all 51 ECMWF ensemble members using the
    15-feature lag-free Amritsar Logistic Regression model (OOF AUC 0.8652, BSS +25.76%).
    """
    t_cols = get_member_cols(df, "temperature_2m")
    td_cols = get_member_cols(df, "dew_point_2m")
    ws_cols = get_member_cols(df, "wind_speed_10m")
    wd_cols = get_member_cols(df, "wind_direction_10m")
    pr_cols = get_member_cols(df, "precipitation")
    cc_cols = get_member_cols(df, "cloud_cover")
    p_cols = get_member_cols(df, "pressure_msl")

    n_hours = len(df)
    n_members = len(t_cols)

    t_arr = df[t_cols].to_numpy(dtype=float)
    td_arr = df[td_cols].to_numpy(dtype=float)
    ws_ms = df[ws_cols].to_numpy(dtype=float) / 3.6
    pr_arr = df[pr_cols].to_numpy(dtype=float)
    cc_arr = df[cc_cols].to_numpy(dtype=float)
    p_arr = df[p_cols].to_numpy(dtype=float)

    if wd_cols and len(wd_cols) == n_members:
        wd_deg = df[wd_cols].to_numpy(dtype=float)
    else:
        wd_deg = np.full((n_hours, n_members), 280.0, dtype=float)

    ttd_arr = t_arr - td_arr
    wd_rad = np.deg2rad(wd_deg)
    wind_u = -ws_ms * np.sin(wd_rad)
    wind_v = -ws_ms * np.cos(wd_rad)

    p_tend_3h = pd.DataFrame(p_arr).diff(3).fillna(0.0).to_numpy(dtype=float)
    rain_3h = pd.DataFrame(pr_arr).rolling(3, min_periods=1).sum().to_numpy(dtype=float)
    cool_6h = (pd.DataFrame(t_arr).shift(6) - pd.DataFrame(t_arr)).fillna(0.0).to_numpy(dtype=float)

    near_sat_exp = np.exp(-np.maximum(ttd_arr, 0.0) / 1.2)
    calm_exp = np.exp(-ws_ms / 1.5)
    sat_x_calm = near_sat_exp * calm_exp

    hour_utc = df["time_utc"].dt.hour.to_numpy(dtype=float)
    hour_rad = 2.0 * np.pi * hour_utc / 24.0
    hour_sin = np.repeat(np.sin(hour_rad)[:, None], n_members, axis=1)
    hour_cos = np.repeat(np.cos(hour_rad)[:, None], n_members, axis=1)

    climo_vec = _lookup_climo_logodds(df["time_utc"], model_cfg["climo_month_hour_rates"])
    climo_logodds = np.repeat(climo_vec[:, None], n_members, axis=1)

    feature_stack = np.stack([
        td_arr,          # dew_point_2m
        ttd_arr,         # era5_ttd
        wind_u,          # era5_wind_u
        wind_v,          # era5_wind_v
        p_arr,           # pressure_msl
        p_tend_3h,       # era5_p_tend_3h
        rain_3h,         # era5_rain_3h
        cool_6h,         # era5_cool_6h
        cc_arr,          # cloud_cover
        near_sat_exp,    # era5_near_sat_exp
        calm_exp,        # era5_calm_exp
        sat_x_calm,      # era5_sat_x_calm
        hour_sin,        # hour_sin
        hour_cos,        # hour_cos
        climo_logodds,   # climo_logodds
    ], axis=-1)

    weights = np.array(model_cfg["raw_weights"], dtype=float)
    intercept = float(model_cfg["raw_intercept"])

    z = np.clip(np.tensordot(feature_stack, weights, axes=([2], [0])) + intercept, -30.0, 30.0)
    probs_pct = (1.0 / (1.0 + np.exp(-z))) * 100.0

    prob_cols = [col.replace("temperature_2m", "fog_prob") for col in t_cols]
    return pd.DataFrame(probs_pct, columns=prob_cols, index=df.index)


def compute_single_series_amritsar_prob(df_hourly: pd.DataFrame, model_cfg: dict) -> pd.DataFrame:
    """
    Runs the 15-feature Amritsar Logistic Regression model on single-series hourly
    verification data (wind_speed_10m already in m/s from API).
    """
    out = df_hourly.copy()
    t_arr = out["temperature_2m"].to_numpy(dtype=float)
    td_arr = out["dew_point_2m"].to_numpy(dtype=float)
    ws_ms = out["wind_speed_10m"].to_numpy(dtype=float)
    wd_deg = out["wind_direction_10m"].fillna(280.0).to_numpy(dtype=float)
    pr_arr = out["precipitation"].fillna(0.0).to_numpy(dtype=float)
    cc_arr = out["cloud_cover"].fillna(0.0).to_numpy(dtype=float)
    p_arr = out["pressure_msl"].to_numpy(dtype=float)

    ttd_arr = t_arr - td_arr
    wd_rad = np.deg2rad(wd_deg)
    wind_u = -ws_ms * np.sin(wd_rad)
    wind_v = -ws_ms * np.cos(wd_rad)

    p_tend_3h = pd.Series(p_arr).diff(3).fillna(0.0).to_numpy(dtype=float)
    rain_3h = pd.Series(pr_arr).rolling(3, min_periods=1).sum().to_numpy(dtype=float)
    cool_6h = (pd.Series(t_arr).shift(6) - pd.Series(t_arr)).fillna(0.0).to_numpy(dtype=float)

    near_sat_exp = np.exp(-np.maximum(ttd_arr, 0.0) / 1.2)
    calm_exp = np.exp(-ws_ms / 1.5)
    sat_x_calm = near_sat_exp * calm_exp

    hour_utc = out["time_utc"].dt.hour.to_numpy(dtype=float)
    hour_rad = 2.0 * np.pi * hour_utc / 24.0
    hour_sin = np.sin(hour_rad)
    hour_cos = np.cos(hour_rad)
    climo_logodds = _lookup_climo_logodds(out["time_utc"], model_cfg["climo_month_hour_rates"])

    X = np.column_stack([
        td_arr,
        ttd_arr,
        wind_u,
        wind_v,
        p_arr,
        p_tend_3h,
        rain_3h,
        cool_6h,
        cc_arr,
        near_sat_exp,
        calm_exp,
        sat_x_calm,
        hour_sin,
        hour_cos,
        climo_logodds,
    ])

    weights = np.array(model_cfg["raw_weights"], dtype=float)
    intercept = float(model_cfg["raw_intercept"])
    z = np.clip(X @ weights + intercept, -30.0, 30.0)
    out["fog_prob_pct"] = (1.0 / (1.0 + np.exp(-z))) * 100.0
    out["ttd_c"] = ttd_arr
    return out


def parse_local_actuals_if_available(uploaded_file=None) -> pd.DataFrame | None:
    """Loads observed station visibility actuals from uploaded file or local 42071_reports.csv if present."""
    raw_df = None
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        for candidate in ["42071_reports.csv", "/Users/ajaykrishna.s@zomato.com/Amristar/42071_reports.csv"]:
            if os.path.exists(candidate):
                raw_df = pd.read_csv(candidate)
                break

    if raw_df is None or "Date" not in raw_df.columns or "Time_UTC" not in raw_df.columns:
        return None

    df_obs = raw_df.copy()
    df_obs["time_utc"] = pd.to_datetime(
        df_obs["Date"].astype(str).str.strip() + " " + df_obs["Time_UTC"].astype(str).str.strip(),
        format="%Y%m%d %H:%M",
        errors="coerce",
    )
    df_obs["Vis_m"] = pd.to_numeric(df_obs["Vis"], errors="coerce") * 1000.0
    df_obs = df_obs.dropna(subset=["time_utc", "Vis_m"]).sort_values("time_utc")
    df_obs["Obs_Fog"] = (df_obs["Vis_m"] <= 1000.0).astype(int)
    df_obs["date_utc"] = df_obs["time_utc"].dt.normalize()
    return df_obs[["time_utc", "date_utc", "Vis_m", "Obs_Fog"]]


def classify_hourly_fog(rh: float, t: float, td: float, ws: float, pr: float, vis_m: float, p_msl: float = 1018.0) -> str:
    is_fog = (
        rh > 95.0
        and (t - td) <= 0.8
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
    if vis_m < 500.0:
        return "Moderate Fog"
    return "Shallow Fog"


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
    """Build the multi-city Fog Pattern Excel sheet matching the requested template."""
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
def render_amritsar_ml_warning(df, prob_df, v_mean, p_mean, opt_threshold_pct: float):
    """Render Amritsar Fog Warning using the validated lag-free Logistic Regression model."""
    prob_mean = prob_df.mean(axis=1)
    prob_p90 = prob_df.quantile(0.90, axis=1)
    member_agree_pct = (prob_df >= opt_threshold_pct).mean(axis=1) * 100.0

    peak_idx = prob_mean.idxmax()
    peak_prob = float(prob_mean.loc[peak_idx])
    peak_p90 = float(prob_p90.loc[peak_idx])
    peak_time = df["time"].loc[peak_idx].strftime("%b %d %H:%M")
    peak_agree = float(member_agree_pct.loc[peak_idx])

    fog_risk_hrs = int((prob_mean >= opt_threshold_pct).sum())
    dense_risk_hrs = int(((prob_mean >= 65.0) & (v_mean < 500.0)).sum())

    pre_mask = df["time_utc"].dt.hour.isin([18, 19, 20, 21])
    pre_prob_max = float(prob_mean[pre_mask].max()) if pre_mask.any() else 0.0

    st.markdown(
        f"### 🎯 Amritsar Fog Warning "
        f"(OOF AUC `{AMRITSAR_MODEL['oof_roc_auc']}`, BSS `+{AMRITSAR_MODEL['oof_brier_skill_score_pct']}%`, "
        f"Decision Cutoff `{opt_threshold_pct:.1f}%`)"
    )

    if dense_risk_hrs >= 2 or peak_prob >= 70.0:
        st.error(
            f"🔴 **AMRITSAR DENSE FOG WARNING (Peak Prob: {peak_prob:.1f}%, P90: {peak_p90:.1f}%):** "
            f"Peak risk at **{peak_time}** with **{peak_agree:.0f}%** of ECMWF ensemble members ≥{opt_threshold_pct:.1f}% threshold. "
            f"**{fog_risk_hrs} hrs** exceed fog cutoff (MSLP mean: **{p_mean.mean():.1f} hPa**)."
        )
    elif fog_risk_hrs >= 1 or peak_prob >= opt_threshold_pct:
        st.warning(
            f"🟠 **AMRITSAR FOG WATCH (Peak Prob: {peak_prob:.1f}%):** "
            f"**{fog_risk_hrs} hrs** exceed the {opt_threshold_pct:.1f}% calibrated fog threshold (peak around **{peak_time}**, "
            f"18–21 UTC precursor max: **{pre_prob_max:.1f}%**)."
        )
    else:
        st.success(
            f"🟢 **AMRITSAR LOW FOG RISK (Peak Prob: {peak_prob:.1f}%):** "
            f"Forecast remains below the {opt_threshold_pct:.1f}% cutoff across the {DAYS}-day horizon (Mean MSLP: **{p_mean.mean():.1f} hPa**)."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak Forecast Fog Prob", f"{peak_prob:.1f}%", f"P90: {peak_p90:.1f}% at {peak_time}")
    c2.metric("Ensemble Agreement", f"{peak_agree:.0f}%", f"Members ≥ {opt_threshold_pct:.1f}%")
    c3.metric(f"Fog-Risk Hours (≥{opt_threshold_pct:.1f}%)", f"{fog_risk_hrs} hrs", f"Dense (<500m): {dense_risk_hrs} hrs")
    c4.metric("Mean MSL Pressure", f"{p_mean.mean():.1f} hPa", f"18–21 UTC Precursor: {pre_prob_max:.0f}%")
    st.markdown("---")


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


def render_amritsar_2week_verification():
    """Fetches last 14 days of ECMWF data, scores last 7 days, and verifies against observed fog days."""
    st.subheader("📊 Last-Week Fog Forecast Verification — Amritsar (31.634°N, 74.872°E)")
    st.caption(
        "Fetches the last 14 days of ECMWF data (7-day spin-up buffer + 7-day verification window), "
        "applies the 15-feature Amritsar Logistic Regression model (`cutoff = 37.5%`), "
        "and cross-checks against observed fog days."
    )

    df_14d, source_label, err = fetch_ecmwf_verification_data(31.634, 74.872, lookback_days=14)
    if df_14d is None or df_14d.empty:
        st.error(f"Unable to fetch last 14 days of ECMWF verification data: {err}")
        return

    st.info(f"**Data Source:** `{source_label}` | Total Hourly Points Fetched: `{len(df_14d)}` (14 days)")

    # Run model across full 14-day series so 3h/6h rolling features are warmed up, then slice last 7 days
    scored_14d = compute_single_series_amritsar_prob(df_14d, AMRITSAR_MODEL)
    cutoff_7d = scored_14d["time_utc"].max() - pd.Timedelta(days=7)
    week_df = scored_14d[scored_14d["time_utc"] > cutoff_7d].copy().reset_index(drop=True)
    week_df["date_utc"] = week_df["time_utc"].dt.normalize()
    week_df["hour_utc"] = week_df["time_utc"].dt.hour

    opt_th_pct = float(AMRITSAR_MODEL.get("optimal_threshold", 0.375)) * 100.0
    synoptic_df = week_df[week_df["hour_utc"].isin([3, 6, 9, 12, 15, 18, 21])].copy()

    # Optional CSV upload or auto-load of local 42071_reports.csv for actual visibility matching
    uploaded_obs = st.file_uploader(
        "Optional: Upload updated `42071_reports.csv` for automatic METAR/SYNOP visibility comparison (or check observed fog days manually below)",
        type=["csv"],
        key="ver_obs_upload",
    )
    obs_actuals = parse_local_actuals_if_available(uploaded_obs)

    # Aggregate daily predictions over the last 7 complete/partial days
    daily_rows = []
    for dt_val, grp in week_df.groupby("date_utc", sort=True):
        syn_grp = grp[grp["hour_utc"].isin([3, 6, 9, 12, 15, 18, 21])]
        p03_series = syn_grp.loc[syn_grp["hour_utc"] == 3, "fog_prob_pct"]
        prob_03utc = float(p03_series.iloc[0]) if not p03_series.empty else float(grp["fog_prob_pct"].max())
        max_prob = float(grp["fog_prob_pct"].max())
        pred_hours = int((grp["fog_prob_pct"] >= opt_th_pct).sum())
        pred_fog_day = int(max_prob >= opt_th_pct)

        row_dict = {
            "Date_UTC": dt_val,
            "Date_Label": dt_val.strftime("%Y-%m-%d (%a)"),
            "03_UTC_Prob_%": round(prob_03utc, 1),
            "Peak_Prob_%": round(max_prob, 1),
            "Pred_Fog_Hrs": pred_hours,
            "Min_T_Td_C": round(float(grp["ttd_c"].min()), 2),
            "Mean_MSLP_hPa": round(float(grp["pressure_msl"].mean()), 1),
            "Model_Pred_Fog": "FOG" if pred_fog_day == 1 else "No Fog",
            "_pred_flag": pred_fog_day,
        }

        if obs_actuals is not None:
            day_obs = obs_actuals[obs_actuals["date_utc"] == dt_val]
            if not day_obs.empty:
                row_dict["Obs_Min_Vis_m"] = float(day_obs["Vis_m"].min())
                row_dict["CSV_Obs_Fog"] = int(day_obs["Obs_Fog"].max())
            else:
                row_dict["Obs_Min_Vis_m"] = np.nan
                row_dict["CSV_Obs_Fog"] = None
        else:
            row_dict["Obs_Min_Vis_m"] = np.nan
            row_dict["CSV_Obs_Fog"] = None

        daily_rows.append(row_dict)

    daily_ver_df = pd.DataFrame(daily_rows)

    # Interactive Manual Checkboxes for Observed Fog Days (pre-populated from CSV if available)
    st.markdown("#### Step 1: Mark Actual Observed Fog Days (Last 7 Days)")
    st.caption("Tick the boxes for days where fog (`Vis ≤ 1000 m`) was actually observed at Amritsar:")

    chk_cols = st.columns(len(daily_ver_df))
    manual_obs_flags = []
    for idx, r in daily_ver_df.iterrows():
        with chk_cols[idx]:
            default_val = bool(r["CSV_Obs_Fog"]) if r["CSV_Obs_Fog"] is not None else False
            checked = st.checkbox(
                f"{r['Date_UTC'].strftime('%b %d')}\n({r['Date_UTC'].strftime('%a')})",
                value=default_val,
                key=f"obs_fog_day_{r['Date_UTC'].strftime('%Y%m%d')}",
            )
            manual_obs_flags.append(1 if checked else 0)

    daily_ver_df["_obs_flag"] = manual_obs_flags
    daily_ver_df["Observed_Fog"] = np.where(daily_ver_df["_obs_flag"] == 1, "FOG Observed", "Clear")

    def _outcome_label(row):
        p, o = row["_pred_flag"], row["_obs_flag"]
        if p == 1 and o == 1:
            return "✅ HIT (True Positive)"
        if p == 0 and o == 0:
            return "✅ CORRECT CLEAR (True Negative)"
        if p == 1 and o == 0:
            return "⚠️ FALSE ALARM (False Positive)"
        return "❌ MISSED FOG (False Negative)"

    daily_ver_df["Verification_Result"] = daily_ver_df.apply(_outcome_label, axis=1)

    # Verification Scorecard
    hits = int(((daily_ver_df["_pred_flag"] == 1) & (daily_ver_df["_obs_flag"] == 1)).sum())
    c_neg = int(((daily_ver_df["_pred_flag"] == 0) & (daily_ver_df["_obs_flag"] == 0)).sum())
    f_alarm = int(((daily_ver_df["_pred_flag"] == 1) & (daily_ver_df["_obs_flag"] == 0)).sum())
    misses = int(((daily_ver_df["_pred_flag"] == 0) & (daily_ver_df["_obs_flag"] == 1)).sum())

    total_days = len(daily_ver_df)
    accuracy_pct = ((hits + c_neg) / total_days * 100.0) if total_days else 0.0
    pod_pct = (hits / (hits + misses) * 100.0) if (hits + misses) > 0 else np.nan
    far_pct = (f_alarm / (hits + f_alarm) * 100.0) if (hits + f_alarm) > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Daily Verification Accuracy", f"{accuracy_pct:.1f}%", f"{hits + c_neg}/{total_days} Days Correct")
    m2.metric("Fog Hit Rate (POD)", f"{pod_pct:.0f}%" if not np.isnan(pod_pct) else "No Obs Fog", f"Hits: {hits} | Misses: {misses}")
    m3.metric("False Alarm Ratio (FAR)", f"{far_pct:.0f}%", f"False Alarms: {f_alarm}")
    m4.metric("Model Cutoff Used", f"{opt_th_pct:.1f}%", f"OOF AUC: {AMRITSAR_MODEL['oof_roc_auc']}")

    st.markdown("#### Step 2: Day-by-Day Prediction vs. Observed Fog Comparison")
    display_cols = [
        "Date_Label",
        "03_UTC_Prob_%",
        "Peak_Prob_%",
        "Pred_Fog_Hrs",
        "Min_T_Td_C",
        "Mean_MSLP_hPa",
        "Model_Pred_Fog",
        "Observed_Fog",
        "Verification_Result",
    ]
    if daily_ver_df["Obs_Min_Vis_m"].notna().any():
        display_cols.insert(6, "Obs_Min_Vis_m")

    st.dataframe(daily_ver_df[display_cols], use_container_width=True, hide_index=True)

    # Time-series verification plot
    st.markdown("#### Step 3: Last-Week Hourly Fog Probability vs. Observed Fog Days")
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_alpha(0)
    style_ax(ax)

    # Shade observed fog days
    for _, r in daily_ver_df[daily_ver_df["_obs_flag"] == 1].iterrows():
        d0 = r["Date_UTC"]
        ax.axvspan(d0, d0 + pd.Timedelta(days=1), color="#ef4444", alpha=0.16, label="Observed Fog Day")

    ax.plot(week_df["time_utc"], week_df["fog_prob_pct"], color="#f43f5e", linewidth=2.0, label="Hourly Fog Prob (%)")
    ax.scatter(
        synoptic_df["time_utc"],
        synoptic_df["fog_prob_pct"],
        color="#38bdf8",
        s=28,
        zorder=4,
        label="Synoptic Slots (03–21 UTC)",
    )
    ax.axhline(opt_th_pct, color="#facc15", linestyle="--", label=f"Fog Decision Cutoff ({opt_th_pct:.1f}%)")
    ax.set_ylabel("Fog Probability (%)", weight="bold")
    ax.set_ylim(0, 105)

    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right", framealpha=0.1, labelcolor="white")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)


location_name = get_location_name(st.session_state.lat, st.session_state.lon, selected_city)
st.subheader(f"🌫️ Ensemble Fog Forecast — {location_name}")
st.caption(
    f"Coordinates: `{st.session_state.lat:.3f}°N, {st.session_state.lon:.3f}°E` | "
    "Fog conditions: RH >95%, T near dew point, wind <2.5 m/s, MSLP ≥1018 hPa, "
    "visibility <1000 m, and PBL height 50–300 m."
)

tab_ecmwf, tab_verify = st.tabs(["EU ECMWF_ENS (Live Forecast)", "📊 2-Week Verification (Amritsar)"])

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

                is_amritsar = is_amritsar_node(st.session_state.lat, st.session_state.lon, selected_city)
                opt_threshold_pct = float(AMRITSAR_MODEL.get("optimal_threshold", 0.375)) * 100.0
                prob_df = None
                if is_amritsar:
                    prob_df = compute_amritsar_ml_probabilities(df, AMRITSAR_MODEL)
                    render_amritsar_ml_warning(
                        df, prob_df, v_mean, p_mean, opt_threshold_pct
                    )

                render_fog_summary(
                    df["time"], t_mean, td_mean, rh_mean, ws_mean, pr_mean, p_mean, v_mean, df_pbl
                )

                if is_amritsar and prob_df is not None:
                    prob_mean = prob_df.mean(axis=1)
                    prob_p10 = prob_df.quantile(0.10, axis=1)
                    prob_p90 = prob_df.quantile(0.90, axis=1)

                    st.markdown("#### Amritsar True-Forecast ML Fog Probability (10-Yr ERA5 Logistic Regression)")
                    fig, ax = plt.subplots(figsize=(12, 4))
                    fig.patch.set_alpha(0)
                    style_ax(ax)
                    ax.fill_between(df["time"], prob_p10, prob_p90, color="#f43f5e", alpha=0.20, label="Ensemble Prob P10–P90")
                    ax.plot(df["time"], prob_mean, color="#f43f5e", linewidth=2.2, label="Mean Forecast Fog Probability (%)")
                    ax.axhline(
                        opt_threshold_pct,
                        color="#facc15",
                        linestyle="--",
                        label=f"Tuned Fog Cutoff ({opt_threshold_pct:.1f}%)",
                    )
                    ax.axhline(70.0, color="#ef4444", linestyle=":", label="Dense Fog Alert Threshold (70%)")
                    ax.set_ylabel("Fog Probability (%)", weight="bold")
                    ax.set_ylim(0, 105)
                    ax.legend(loc="upper right", framealpha=0.1, labelcolor="white")
                    plt.tight_layout()
                    st.pyplot(fig, clear_figure=True)

                st.markdown("#### Mean Sea Level Pressure (MSLP)")
                fig, ax = plt.subplots(figsize=(12, 4))
                fig.patch.set_alpha(0)
                style_ax(ax)
                ax.fill_between(df["time"], p_p10, p_p90, color="#ec4899", alpha=0.18, label="MSLP P10–P90")
                ax.plot(df["time"], p_mean, color="#ec4899", linewidth=2, label="Mean Pressure (hPa)")
                ax.axhline(1018.1, color="#10b981", linestyle="--", label="Fog Subsidence Ridge (1018.1 hPa)")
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

with tab_verify:
    render_amritsar_2week_verification()