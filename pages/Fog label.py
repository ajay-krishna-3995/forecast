import base64
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from lxml import etree, html

# ==============================================================================
# 0. PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND)
# ==============================================================================
st.set_page_config(
    page_title="Amritsar (42071) Fog Forecast",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 1. REPO-RELATIVE MODEL PATH & CONSTANTS
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parent
MODEL_JSON_PATH = REPO_ROOT / "amritsar_fog_forecast_results.json"
FORECAST_LOG_PATH = REPO_ROOT / "forecast_verification_log.csv"

DEFAULT_STATION = "42071"
LAT = 31.6340
LON = 74.8723
SYNOPTIC_HOURS_UTC = {0, 3, 6, 9, 12, 15, 18, 21}
CLIMATOLOGICAL_FOG_RATE = 0.4651  # Overall winter base rate (Nov 15 - Feb 29)

OGIMET_URL = "https://www.ogimet.com/cgi-bin/gsynres"
OGIMET_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

OGIMET_FIELDS = [
    "T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ddd", "ff", "P", "Prec", "Vis", "Nt", "Nh"
]
OGIMET_DEFAULT_COLS = [
    "T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ddd", "ff", "P",
    "Prec", "Nt", "Nh", "Vis", "WW", "W1", "W2"
]

DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
TIME_RE = re.compile(r"^(\d{2}):(\d{2})$")
BOTH_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})\s+(\d{2}):(\d{2})$")
PLACEHOLDER_RE = re.compile(r"^-+$")
PREC_WINDOW_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)(?:\s*/\s*(\d+)\s*h)?", re.IGNORECASE)

WIND_DIR_MAP = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}

# Diurnal-seasonal climatological fog rates by UTC synoptic hour for Amritsar winter
# (derived from 13-winter training climatology; peak radiation fog at 00-03 UTC / 05:30-08:30 IST)
HOURLY_CLIM_RATES_UTC = {
    0: 0.72,
    3: 0.74,
    6: 0.42,
    9: 0.18,
    12: 0.16,
    15: 0.34,
    18: 0.52,
    21: 0.64,
}


# ==============================================================================
# 2. IN-MEMORY OGIMET SYNOP FETCHER (SAFE PARSING + RAISES ON FAILURE)
# ==============================================================================
def canon(text: str) -> str:
    t = re.sub(r"\s+", "", text).split("(")[0]
    for name in ("Tmax", "Tmin", "Td", "Ta", "Hr", "ddd", "ff", "Prec",
                 "Vis", "WW", "W1", "W2", "Date"):
        if t.startswith(name):
            return name
    if t.startswith("P"):
        return "P"
    if t.startswith("N"):
        return t if t in ("Nt", "Nh") else "N"
    if t.startswith("T"):
        return "T"
    return t


def find_table(tree):
    for table in tree.iter("table"):
        rows = table.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr")
        for r in rows:
            cells = r.xpath("./td|./th")
            if any(re.sub(r"\s+", "", c.text_content()).startswith("Tmin") for c in cells):
                return rows, cells
    return None, None


def clean_str(s: str) -> str:
    s = s.strip()
    return "" if PLACEHOLDER_RE.match(s) else s


def parse_num(s: str):
    s = clean_str(s)
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_ogimet_page(tree):
    rows, head = find_table(tree)
    if rows is None:
        return None
    cols = [canon(c.text_content()) for c in head]
    cols = cols[cols.index("T"):] if "T" in cols else OGIMET_DEFAULT_COLS
    idx = {}
    for i, name in enumerate(cols):
        idx.setdefault(name, i)

    records = []
    for tr in rows:
        texts = [c.text_content().strip() for c in tr.xpath("./td|./th")]
        dt, vals = None, None
        for i, t in enumerate(texts):
            m = BOTH_RE.match(t)
            if m:
                mo, d, y, hh, mi = map(int, m.groups())
                dt, vals = datetime(y, mo, d, hh, mi, tzinfo=timezone.utc), texts[i + 1:]
                break
            m = DATE_RE.match(t)
            if m and i + 1 < len(texts) and TIME_RE.match(texts[i + 1]):
                mo, d, y = map(int, m.groups())
                hh, mi = map(int, TIME_RE.match(texts[i + 1]).groups())
                dt, vals = datetime(y, mo, d, hh, mi, tzinfo=timezone.utc), texts[i + 2:]
                break
        if dt is None:
            continue
        rec = {"dt": dt}
        for name in OGIMET_FIELDS:
            j = idx.get(name)
            rec[name] = clean_str(vals[j]) if j is not None and j < len(vals) else ""
        records.append(rec)
    return records


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ogimet_in_memory(station: str, end_utc_iso: str, ndays: int = 11, attempts: int = 5) -> pd.DataFrame:
    """
    Fetches last `ndays` of Ogimet SYNOP reports into a DataFrame.
    Catches HTTP and lxml HTML parse errors cleanly and raises RuntimeError on failure
    so empty results are never cached.
    """
    end_utc = datetime.fromisoformat(end_utc_iso)
    start_utc = end_utc - timedelta(days=ndays - 1)

    params = {
        "ind": station,
        "lang": "en",
        "decoded": "yes",
        "ndays": ndays,
        "ano": end_utc.year,
        "mes": f"{end_utc.month:02d}",
        "day": f"{end_utc.day:02d}",
        "hora": f"{end_utc.hour:02d}",
    }

    records = None
    last_err = "No HTTP 200 response"
    for i in range(attempts):
        try:
            r = requests.get(OGIMET_URL, params=params, headers=OGIMET_HEADERS, timeout=90)
            if r.status_code == 200 and r.content:
                parsed = parse_ogimet_page(html.fromstring(r.content))
                if parsed is not None:
                    records = parsed
                    break
                last_err = "Ogimet SYNOP table not found in HTML response"
            else:
                last_err = f"HTTP {r.status_code}"
        except (requests.RequestException, etree.ParserError, etree.XMLSyntaxError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if i < attempts - 1:
            time.sleep(2 * (i + 1))

    if records is None:
        raise RuntimeError(f"Ogimet download failed after {attempts} attempts ({last_err}).")

    rows = []
    for rec in sorted(records, key=lambda x: x["dt"], reverse=True):
        dt = rec["dt"]
        if start_utc <= dt <= end_utc:
            row = {
                "Date_UTC": dt.strftime("%Y-%m-%d"),
                "Time_UTC": dt.strftime("%H:%M"),
            }
            for k in OGIMET_FIELDS:
                if k in ("ddd", "Prec", "WW", "W1", "W2"):
                    row[k] = rec[k]
                else:
                    val = parse_num(rec[k])
                    row[k] = val if val is not None else rec[k]
            rows.append(row)

    df_out = pd.DataFrame(rows)
    if df_out.empty:
        raise RuntimeError(
            f"Ogimet returned 0 SYNOP rows for station {station} between "
            f"{start_utc:%Y-%m-%d %H:%M} and {end_utc:%Y-%m-%d %H:%M} UTC."
        )
    return df_out


# ==============================================================================
# 3. IN-MEMORY DOMAIN CLEANING & QC PIPELINE
# ==============================================================================
def parse_precip_hourly_rate(prec_series: pd.Series) -> pd.Series:
    """
    Converts Ogimet accumulated precipitation strings ('4.0/6h', '12.0/24h', 'Tr/6h')
    into hourly mm/h equivalent matching Open-Meteo hourly precipitation.
    """
    def _convert(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if not s:
            return np.nan
        if s.lower().startswith("tr"):
            return 0.0
        m = PREC_WINDOW_RE.match(s)
        if not m:
            return np.nan
        amount = float(m.group(1))
        hours = float(m.group(2)) if m.group(2) else 1.0
        return amount / max(hours, 1.0)

    return prec_series.apply(_convert)


def clean_ogimet_in_memory(ds_raw: pd.DataFrame, apply_winter_filter: bool = True) -> pd.DataFrame:
    """
    Cleans raw Ogimet SYNOP DataFrame in memory:
    - Keeps exact 3-hourly synoptic reports (00, 03, 06, ..., 21 UTC) without off-hour overwriting
    - Preserves cold nights (-5 °C to 40 °C) and Feb 29
    - Excludes dry haze (Vis <= 1000 m with T - Td > 2.0 °C) from Fog_Label
    - Normalizes accumulated rainfall /Xh to hourly mm/h
    """
    if ds_raw is None or ds_raw.empty:
        return pd.DataFrame()

    ds = ds_raw.copy()
    ds["Datetime_UTC"] = pd.to_datetime(
        ds["Date_UTC"].astype(str) + " " + ds["Time_UTC"].astype(str),
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    ds = ds.dropna(subset=["Datetime_UTC"]).copy()

    # Keep ONLY exact 3-hourly synoptic timestamps (00, 03, ..., 21 UTC) so off-hour reports
    # never overwrite true synoptic reports
    exact_3h_mask = (ds["Datetime_UTC"].dt.minute == 0) & (
        ds["Datetime_UTC"].dt.hour.isin(SYNOPTIC_HOURS_UTC)
    )
    ds = ds[exact_3h_mask].copy()

    if apply_winter_filter:
        m = ds["Datetime_UTC"].dt.month
        d = ds["Datetime_UTC"].dt.day
        winter_mask = ((m == 11) & (d >= 15)) | (m == 12) | (m == 1) | ((m == 2) & (d <= 29))
        daily_ds = ds[winter_mask].copy()
    else:
        daily_ds = ds.copy()

    if daily_ds.empty:
        return pd.DataFrame()

    daily_ds["Prec_mm"] = parse_precip_hourly_rate(daily_ds["Prec"])

    numeric_cols = ["T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ff", "P", "Vis"]
    for col in numeric_cols:
        if col in daily_ds.columns:
            daily_ds[col] = pd.to_numeric(daily_ds[col], errors="coerce")

    daily_ds = daily_ds.sort_values("Datetime_UTC").reset_index(drop=True)

    # Preserve calm ('CAL') as ff = 0.0
    ddd_upper = daily_ds["ddd"].astype(str).str.strip().str.upper()
    is_calm = ddd_upper == "CAL"
    daily_ds.loc[is_calm, "ff"] = daily_ds.loc[is_calm, "ff"].fillna(0.0)

    daily_ds["ddd_clean"] = ddd_upper.where(ddd_upper.isin(WIND_DIR_MAP.keys()), np.nan)
    daily_ds["ddd_clean"] = daily_ds["ddd_clean"].ffill().bfill()
    daily_ds["Wind_Deg"] = daily_ds["ddd_clean"].map(WIND_DIR_MAP).fillna(270.0)

    # Physical outlier bounds (-5°C to 40°C preserves cold January nights)
    daily_ds["T"] = daily_ds["T"].where((daily_ds["T"] >= -5.0) & (daily_ds["T"] <= 40.0), np.nan)
    daily_ds["Td"] = daily_ds["Td"].where((daily_ds["Td"] >= -10.0) & (daily_ds["Td"] <= 30.0), np.nan)
    daily_ds["Hr"] = daily_ds["Hr"].where((daily_ds["Hr"] >= 20.0) & (daily_ds["Hr"] <= 100.0), np.nan)
    daily_ds["ff"] = daily_ds["ff"].where((daily_ds["ff"] >= 0.0) & (daily_ds["ff"] <= 90.0), np.nan)
    daily_ds["P"] = daily_ds["P"].where((daily_ds["P"] >= 980.0) & (daily_ds["P"] <= 1035.0), np.nan)

    drop_cols = ["ddd", "Prec", "Time_UTC", "Date_UTC", "Nt", "Nh", "ddd_clean", "Unnamed: 0"]
    daily_ds = daily_ds.drop(columns=[c for c in drop_cols if c in daily_ds.columns])

    # Convert Vis from km to m and ff from km/h to m/s
    daily_ds["Vis"] = daily_ds["Vis"] * 1000.0
    daily_ds["ff"] = daily_ds["ff"] / 3.6
    daily_ds["Prec_mm"] = daily_ds["Prec_mm"].fillna(0.0)

    weather_cols = ["T", "ff", "Hr", "Td", "P", "Ta"]
    existing_cols = [col for col in weather_cols if col in daily_ds.columns]
    daily_ds[existing_cols] = daily_ds[existing_cols].interpolate(
        method="linear", limit_direction="both"
    )
    if "Ta" not in daily_ds.columns or daily_ds["Ta"].isna().any():
        e_hpa = (daily_ds["Hr"] / 100.0) * 6.105 * np.exp((17.27 * daily_ds["T"]) / (237.7 + daily_ds["T"]))
        est_ta = daily_ds["T"] + 0.33 * e_hpa - 0.70 * daily_ds["ff"] - 4.00
        daily_ds["Ta"] = daily_ds.get("Ta", pd.Series(np.nan, index=daily_ds.index)).fillna(est_ta)

    daily_ds["T-Td"] = (daily_ds["T"] - daily_ds["Td"]).clip(lower=0.0)

    # Fog requires Vis <= 1000 m AND near-saturation (T - Td <= 2.0 °C); dry haze is excluded
    daily_ds["Vis"] = pd.to_numeric(daily_ds["Vis"], errors="coerce")
    daily_ds = daily_ds.dropna(subset=["Vis"]).copy()
    daily_ds["Dry_Haze_Flag"] = ((daily_ds["Vis"] <= 1000.0) & (daily_ds["T-Td"] > 2.0)).astype(int)
    daily_ds["Fog_Label"] = ((daily_ds["Vis"] <= 1000.0) & (daily_ds["T-Td"] <= 2.0)).astype(int)

    daily_ds = (
        daily_ds.sort_values("Datetime_UTC")
        .drop_duplicates(subset=["Datetime_UTC"], keep="last")
        .reset_index(drop=True)
    )
    return daily_ds


# ==============================================================================
# 4. REPO MODEL ARTIFACT & 51-MEMBER ECMWF ENSEMBLE FORECASTING
# ==============================================================================
@st.cache_resource
def parse_ml_artifact(raw_bytes: bytes):
    payload = json.loads(raw_bytes.decode("utf-8"))
    artifact = payload.get("artifact", payload)
    threshold = float(
        payload.get("evaluation", {}).get(
            "optimal_threshold",
            payload.get("metadata", {}).get("optimal_threshold", 0.40),
        )
    )
    return artifact, threshold


def load_repo_ml_artifact(uploaded_json=None):
    if uploaded_json is not None:
        return parse_ml_artifact(uploaded_json.getvalue()), uploaded_json.name
    for p in (MODEL_JSON_PATH, REPO_ROOT / "amritsar_fog_forecast_results_2.json"):
        if p.exists():
            return parse_ml_artifact(p.read_bytes()), p.name
    return (None, 0.40), None


def predict_from_artifact(df_features: pd.DataFrame, model_artifact: dict) -> np.ndarray:
    cols = model_artifact["feature_columns"]
    medians = np.array(model_artifact["imputer"]["statistics"], dtype=float)
    means = np.array(model_artifact["scaler"]["mean"], dtype=float)
    scales = np.array(model_artifact["scaler"]["scale"], dtype=float)
    coefs = np.array(model_artifact["model"]["coef"], dtype=float)
    intercept = float(model_artifact["model"]["intercept"])

    X = df_features.reindex(columns=cols).to_numpy(dtype=float)
    nan_rows, nan_cols = np.where(np.isnan(X))
    if len(nan_rows) > 0:
        X[nan_rows, nan_cols] = medians[nan_cols]

    X_scaled = (X - means) / scales
    logits = X_scaled @ coefs + intercept
    return 1.0 / (1.0 + np.exp(-logits))


def get_member_map(df: pd.DataFrame, variable: str) -> dict:
    """Maps exact member key ('control', '_member01'...'_member50') -> column name."""
    mapping = {}
    for col in df.columns:
        if col == variable:
            mapping["control"] = col
        elif col.startswith(f"{variable}_member"):
            suffix = col[len(variable):]
            mapping[suffix] = col
    return mapping


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ecmwf_ensemble_51(lat: float = LAT, lon: float = LON, forecast_days: int = 10):
    url = "https://ensemble-api.open-meteo.com/v1/ensemble"
    params = {
        "latitude": lat,
        "longitude": lon,
        "models": "ecmwf_ifs025",
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "apparent_temperature",
            "precipitation",
            "pressure_msl",
            "wind_speed_10m",
            "wind_direction_10m",
            "visibility",
        ]),
        "wind_speed_unit": "ms",
        "past_days": 1,
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    hourly = pd.DataFrame(data["hourly"])
    hourly["Datetime_UTC"] = pd.to_datetime(hourly["time"])
    hourly = hourly.drop(columns=["time"]).sort_values("Datetime_UTC").reset_index(drop=True)
    df_3h = hourly[hourly["Datetime_UTC"].dt.hour.isin(SYNOPTIC_HOURS_UTC)].copy().reset_index(drop=True)

    api_schema_info = {
        "has_native_vis": bool(get_member_map(df_3h, "visibility")),
        "has_native_ta": bool(get_member_map(df_3h, "apparent_temperature")),
        "has_native_p": bool(get_member_map(df_3h, "pressure_msl")),
        "has_native_wd": bool(get_member_map(df_3h, "wind_direction_10m")),
    }
    return df_3h, api_schema_info


def prepare_3h_obs_grid(clean_obs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Reindexes exact 3-hourly synoptic reports onto a continuous 3h UTC grid,
    leaving Prec_mm as NaN at missing slots before forward-fill/interpolation,
    and marking missing slots with Is_Interpolated = 1.
    """
    obs = clean_obs_df.drop(columns=["Tmax", "Tmin"], errors="ignore").copy()
    obs["Datetime_UTC"] = pd.to_datetime(obs["Datetime_UTC"])
    obs = obs[
        (obs["Datetime_UTC"].dt.minute == 0)
        & (obs["Datetime_UTC"].dt.hour.isin(SYNOPTIC_HOURS_UTC))
    ].copy()
    obs = (
        obs.sort_values("Datetime_UTC")
        .drop_duplicates(subset=["Datetime_UTC"], keep="last")
        .reset_index(drop=True)
    )
    if obs.empty:
        return pd.DataFrame()

    grid = pd.date_range(obs["Datetime_UTC"].min(), obs["Datetime_UTC"].max(), freq="3h")
    real_timestamps = set(obs["Datetime_UTC"])

    obs = (
        obs.set_index("Datetime_UTC")
        .reindex(grid)
        .rename_axis("Datetime_UTC")
        .reset_index()
    )
    obs["Is_Interpolated"] = (~obs["Datetime_UTC"].isin(real_timestamps)).astype(int)

    interp_cols = ["T", "Td", "Hr", "Ta", "ff", "P", "Vis", "Wind_Deg"]
    for col in interp_cols:
        obs[col] = pd.to_numeric(obs[col], errors="coerce")
    obs[interp_cols] = obs[interp_cols].interpolate(method="linear", limit_direction="both")

    # Do not fabricate 0 rain for missing slots; carry nearest valid rate before filling remaining NaNs
    obs["Prec_mm"] = pd.to_numeric(obs["Prec_mm"], errors="coerce").ffill().bfill().fillna(0.0)
    obs["T-Td"] = (obs["T"] - obs["Td"]).clip(lower=0.0)
    obs["Fog_Label"] = ((obs["Vis"] <= 1000.0) & (obs["T-Td"] <= 2.0)).astype(int)
    obs["Is_Observed"] = 1
    return obs


def build_hybrid_member_features(obs_df: pd.DataFrame, member_fcst_df: pd.DataFrame):
    if obs_df is not None and not obs_df.empty:
        t_obs_max = obs_df["Datetime_UTC"].max()
        future_fcst = member_fcst_df[member_fcst_df["Datetime_UTC"] > t_obs_max].copy()
        future_fcst["Is_Observed"] = 0
        future_fcst["Is_Interpolated"] = 0
        obs_core = obs_df[
            [
                "Datetime_UTC", "T", "Td", "Hr", "Ta", "ff", "P",
                "Vis", "Prec_mm", "Wind_Deg", "Is_Observed", "Is_Interpolated",
            ]
        ].copy()
        g = (
            pd.concat([obs_core, future_fcst], ignore_index=True)
            .sort_values("Datetime_UTC")
            .reset_index(drop=True)
        )
    else:
        g = member_fcst_df.copy().sort_values("Datetime_UTC").reset_index(drop=True)
        g["Is_Observed"] = 0
        g["Is_Interpolated"] = 0

    interp_cols = ["T", "Td", "Hr", "Ta", "ff", "P", "Vis", "Wind_Deg"]
    for col in interp_cols:
        g[col] = pd.to_numeric(g[col], errors="coerce")

    g[["T", "Td", "Hr", "ff", "P", "Wind_Deg"]] = g[
        ["T", "Td", "Hr", "ff", "P", "Wind_Deg"]
    ].interpolate(method="linear", limit_direction="both")

    if g["Ta"].isna().any():
        e_hpa = (g["Hr"] / 100.0) * 6.105 * np.exp((17.27 * g["T"]) / (237.7 + g["T"]))
        est_ta = g["T"] + 0.33 * e_hpa - 0.70 * g["ff"] - 4.00
        g["Ta"] = g["Ta"].fillna(pd.Series(est_ta, index=g.index))

    vis_missing_mask = g["Vis"].isna()
    n_vis_substituted = int(vis_missing_mask.sum())
    if n_vis_substituted > 0:
        spread = (g["T"] - g["Td"]).clip(lower=0.0)
        rh = g["Hr"].clip(1.0, 100.0)
        est_vis = (
            6000.0
            * np.exp(-0.085 * np.maximum(rh - 70.0, 0.0))
            * (1.0 + 1.4 * spread)
        )
        est_vis = np.where(g["ff"] > 2.5, est_vis * (1.0 + 0.45 * (g["ff"] - 2.5)), est_vis)
        est_vis = np.clip(est_vis, 50.0, 10000.0)
        g["Vis"] = g["Vis"].fillna(pd.Series(est_vis, index=g.index))

    g["Prec_mm"] = pd.to_numeric(g["Prec_mm"], errors="coerce").ffill().bfill().fillna(0.0)
    g["T-Td"] = (g["T"] - g["Td"]).clip(lower=0.0)
    g["Fog_Label"] = ((g["Vis"] <= 1000.0) & (g["T-Td"] <= 2.0)).astype(int)

    g["Wind_sin"] = np.sin(np.deg2rad(g["Wind_Deg"]))
    g["Wind_cos"] = np.cos(np.deg2rad(g["Wind_Deg"]))

    hour = g["Datetime_UTC"].dt.hour
    doy = g["Datetime_UTC"].dt.dayofyear
    g["Hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    g["Hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    g["Season_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    g["Season_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    # 8-slot daily grid (00..21 UTC): diff(2)=6h, shift(8)=24h
    g["Spread_trend_6h"] = g["T-Td"].diff(2).fillna(0.0)
    g["Vis_trend_6h"] = g["Vis"].diff(2).fillna(0.0)
    g["T_trend_6h"] = g["T"].diff(2).fillna(0.0)
    g["P_trend_6h"] = g["P"].diff(2).fillna(0.0)

    g["Vis_lag_24h"] = g["Vis"].shift(8).bfill()
    g["T_Td_lag_24h"] = g["T-Td"].shift(8).bfill()
    g["Rh_lag_24h"] = g["Hr"].shift(8).bfill()
    g["Fog_roll_6h"] = g["Fog_Label"].rolling(2, min_periods=1).mean()
    g["P_lag_24h"] = g["P"].shift(8).bfill()

    g["Near_Saturation"] = (g["T-Td"] <= 1.5).astype(int)
    g["Calm_Wind"] = (g["ff"] <= 2.0).astype(int)
    g["High_Rh"] = (g["Hr"] >= 92.0).astype(int)
    g["Fog_Regime_Interaction"] = g["Near_Saturation"] * g["Calm_Wind"]
    g["Wind_Spread_Interaction"] = g["ff"] * g["T-Td"]

    return g, n_vis_substituted


def classify_fog_tier_same_slot(prob: float, member_pct: float, threshold: float) -> str:
    """Evaluates alert tier from a single time slot's probability and member agreement."""
    if prob >= 0.70 and member_pct >= 65.0:
        return "HIGH FOG RISK"
    elif prob >= threshold or member_pct >= 50.0:
        return "MODERATE FOG (ALERT)"
    elif prob >= 0.25 or member_pct >= 25.0:
        return "FOG WATCH"
    return "CLEAR / LOW RISK"


def horizon_confidence_label(lead_hours: float) -> str:
    if lead_hours <= 6.0:
        return "High (Nowcast +6h)"
    elif lead_hours <= 24.0:
        return "Moderate (Day 1 NWP)"
    elif lead_hours <= 72.0:
        return "Fair (Days 2–3 NWP)"
    return "Low (>72h Extended)"


def run_forecast_pipeline(
    clean_obs_df: pd.DataFrame,
    artifact: dict,
    threshold: float,
    lat: float,
    lon: float,
    forecast_days: int,
    run_utc: datetime,
):
    obs_3h = (
        prepare_3h_obs_grid(clean_obs_df)
        if (clean_obs_df is not None and not clean_obs_df.empty)
        else pd.DataFrame()
    )
    has_obs = not obs_3h.empty
    latest_obs_utc = obs_3h["Datetime_UTC"].max() if has_obs else None

    raw_ens, api_schema_info = fetch_ecmwf_ensemble_51(
        lat=lat, lon=lon, forecast_days=forecast_days
    )

    t_map = get_member_map(raw_ens, "temperature_2m")
    td_map = get_member_map(raw_ens, "dew_point_2m")
    rh_map = get_member_map(raw_ens, "relative_humidity_2m")
    ff_map = get_member_map(raw_ens, "wind_speed_10m")
    pr_map = get_member_map(raw_ens, "precipitation")

    ta_map = get_member_map(raw_ens, "apparent_temperature")
    wd_map = get_member_map(raw_ens, "wind_direction_10m")
    p_map = get_member_map(raw_ens, "pressure_msl")
    vis_map = get_member_map(raw_ens, "visibility")

    member_keys = sorted(t_map.keys())
    for req_name, req_map in [("dew_point_2m", td_map), ("relative_humidity_2m", rh_map),
                              ("wind_speed_10m", ff_map), ("precipitation", pr_map)]:
        if set(req_map.keys()) != set(member_keys):
            raise ValueError(
                f"Ensemble member mismatch between temperature_2m ({len(member_keys)}) "
                f"and {req_name} ({len(req_map)})."
            )

    member_probs = {}
    hybrid_timeline = None
    total_vis_substituted = 0

    for m_key in member_keys:
        m_raw_df = pd.DataFrame({
            "Datetime_UTC": raw_ens["Datetime_UTC"],
            "T": raw_ens[t_map[m_key]],
            "Td": raw_ens[td_map[m_key]],
            "Hr": raw_ens[rh_map[m_key]],
            "Ta": raw_ens[ta_map[m_key]] if m_key in ta_map else np.nan,
            "ff": raw_ens[ff_map[m_key]],
            "Wind_Deg": raw_ens[wd_map[m_key]] if m_key in wd_map else 270.0,
            "P": raw_ens[p_map[m_key]] if m_key in p_map else 1017.0,
            "Prec_mm": raw_ens[pr_map[m_key]],
            "Vis": raw_ens[vis_map[m_key]] if m_key in vis_map else np.nan,
        })

        feat_m, n_sub = build_hybrid_member_features(obs_3h, m_raw_df)
        total_vis_substituted += n_sub
        if hybrid_timeline is None:
            hybrid_timeline = feat_m[["Datetime_UTC", "Is_Observed", "Is_Interpolated"]].copy()

        col_label = "Fog_Prob_control" if m_key == "control" else f"Fog_Prob{m_key}"
        member_probs[col_label] = predict_from_artifact(feat_m, artifact)

    probs_df = pd.DataFrame(member_probs)

    t_cols = [t_map[k] for k in member_keys]
    td_cols = [td_map[k] for k in member_keys]
    rh_cols = [rh_map[k] for k in member_keys]
    ff_cols = [ff_map[k] for k in member_keys]
    p_cols = [p_map[k] for k in member_keys if k in p_map]

    if has_obs:
        future_ens = raw_ens[raw_ens["Datetime_UTC"] > latest_obs_utc].copy()
        ens_weather_future = pd.DataFrame({
            "Datetime_UTC": future_ens["Datetime_UTC"],
            "T": future_ens[t_cols].mean(axis=1),
            "Td": future_ens[td_cols].mean(axis=1),
            "Hr": future_ens[rh_cols].mean(axis=1),
            "ff": future_ens[ff_cols].mean(axis=1),
            "P": future_ens[p_cols].mean(axis=1) if p_cols else 1017.0,
        })
        obs_weather = obs_3h[["Datetime_UTC", "T", "Td", "Hr", "ff", "P"]].copy()
        weather_merged = (
            pd.concat([obs_weather, ens_weather_future], ignore_index=True)
            .sort_values("Datetime_UTC")
            .reset_index(drop=True)
        )
    else:
        weather_merged = pd.DataFrame({
            "Datetime_UTC": raw_ens["Datetime_UTC"],
            "T": raw_ens[t_cols].mean(axis=1),
            "Td": raw_ens[td_cols].mean(axis=1),
            "Hr": raw_ens[rh_cols].mean(axis=1),
            "ff": raw_ens[ff_cols].mean(axis=1),
            "P": raw_ens[p_cols].mean(axis=1) if p_cols else 1017.0,
        })

    source_labels = np.where(
        hybrid_timeline["Is_Observed"] == 1,
        np.where(hybrid_timeline["Is_Interpolated"] == 1, "OBS_INTERP", "LIVE_OBS (Ogimet)"),
        "ECMWF_51_ENS",
    )

    valid_utc = hybrid_timeline["Datetime_UTC"] + pd.Timedelta(hours=6)
    run_ts_naive = pd.Timestamp(run_utc).tz_localize(None)
    lead_hours = (valid_utc - run_ts_naive).dt.total_seconds().div(3600.0).round(1)

    forecast_df = pd.DataFrame({
        "Input_UTC": hybrid_timeline["Datetime_UTC"],
        "Weather_IST": hybrid_timeline["Datetime_UTC"] + pd.Timedelta(hours=5, minutes=30),
        "Valid_UTC": valid_utc,
        "Valid_IST": valid_utc + pd.Timedelta(hours=5, minutes=30),
        "Lead_Hours": lead_hours,
        "Horizon_Skill": [horizon_confidence_label(lh) for lh in lead_hours],
        "Source": source_labels,
        "T": weather_merged["T"].round(2),
        "Td": weather_merged["Td"].round(2),
        "T-Td": (weather_merged["T"] - weather_merged["Td"]).round(2),
        "Hr": weather_merged["Hr"].round(1),
        "ff": weather_merged["ff"].round(2),
        "P": weather_merged["P"].round(1),
        "Fog_Prob_P10": probs_df.quantile(0.10, axis=1).round(4),
        "Fog_Prob_Mean": probs_df.mean(axis=1).round(4),
        "Fog_Prob_Median": probs_df.quantile(0.50, axis=1).round(4),
        "Fog_Prob_P90": probs_df.quantile(0.90, axis=1).round(4),
        "Members_Alert_Pct": ((probs_df >= threshold).mean(axis=1) * 100.0).round(1),
    })

    if has_obs:
        start_utc = latest_obs_utc + pd.Timedelta(hours=6)
    else:
        start_utc = run_ts_naive.floor("3h")

    end_utc = start_utc + pd.Timedelta(days=forecast_days)
    mask = (forecast_df["Valid_UTC"] >= start_utc) & (forecast_df["Valid_UTC"] <= end_utc)

    forecast_out = forecast_df.loc[mask].copy().reset_index(drop=True)
    members_out = probs_df.loc[mask].copy().reset_index(drop=True)

    forecast_out["Fog_Alert"] = (forecast_out["Fog_Prob_Mean"] >= threshold).astype(int)
    forecast_out["Risk_Tier"] = [
        classify_fog_tier_same_slot(p, pct, threshold)
        for p, pct in zip(forecast_out["Fog_Prob_Mean"], forecast_out["Members_Alert_Pct"])
    ]

    diagnostics = {
        "n_members": len(member_keys),
        "avg_vis_substituted_per_member": round(total_vis_substituted / max(len(member_keys), 1), 1),
        **api_schema_info,
    }
    return forecast_out, members_out, obs_3h, diagnostics


# ==============================================================================
# 5. AUTOMATIC PERSISTENT LOGGING & LEAD-TIME BRIER SKILL SCORE VERIFICATION
# ==============================================================================
def push_log_to_github_if_configured(csv_content: str, commit_msg: str) -> str:
    """
    If GITHUB_TOKEN and GITHUB_REPO are set in st.secrets, commits the verification log
    to GitHub so it survives Streamlit Cloud container restarts.
    """
    gh_token = st.secrets.get("GITHUB_TOKEN", "")
    gh_repo = st.secrets.get("GITHUB_REPO", "")  # e.g. "username/amritsar-fog"
    gh_path = st.secrets.get("GITHUB_LOG_PATH", "forecast_verification_log.csv")
    if not gh_token or not gh_repo:
        return "Local/Session Log (set GITHUB_TOKEN & GITHUB_REPO in st.secrets for cloud persistence)"

    api_url = f"https://api.github.com/repos/{gh_repo}/contents/{gh_path}"
    headers = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
    }
    sha = None
    get_resp = requests.get(api_url, headers=headers, timeout=15)
    if get_resp.status_code == 200:
        sha = get_resp.json().get("sha")

    payload = {
        "message": commit_msg,
        "content": base64.b64encode(csv_content.encode("utf-8")).decode("ascii"),
    }
    if sha:
        payload["sha"] = sha

    put_resp = requests.put(api_url, headers=headers, json=payload, timeout=20)
    if put_resp.status_code in (200, 201):
        return f"Synced to GitHub ({gh_repo}/{gh_path})"
    return f"Local Log Saved (GitHub sync HTTP {put_resp.status_code})"


def auto_log_forecast_run(
    forecast_df: pd.DataFrame, obs_df: pd.DataFrame, run_utc: datetime
) -> str:
    """Automatically saves each run once per Run_UTC without requiring a button press."""
    run_key = run_utc.strftime("%Y-%m-%d %H:%M")
    if st.session_state.get("last_logged_run_utc") == run_key:
        return st.session_state.get("last_log_status", "Already logged for this run.")

    last_obs_fog = (
        int(obs_df[obs_df["Is_Interpolated"] == 0].iloc[-1]["Fog_Label"])
        if (not obs_df.empty and (obs_df["Is_Interpolated"] == 0).any())
        else np.nan
    )

    log_rows = forecast_df[
        ["Valid_UTC", "Valid_IST", "Lead_Hours", "Source", "Fog_Prob_Mean", "Members_Alert_Pct", "Fog_Alert"]
    ].copy()
    log_rows.insert(0, "Run_UTC", run_key)
    log_rows["Persistence_Fog_Prob"] = last_obs_fog

    if "verif_log_df" in st.session_state:
        existing = st.session_state["verif_log_df"]
    elif FORECAST_LOG_PATH.exists():
        existing = pd.read_csv(FORECAST_LOG_PATH)
    else:
        existing = pd.DataFrame()

    combined = (
        pd.concat([existing, log_rows], ignore_index=True)
        .drop_duplicates(subset=["Run_UTC", "Valid_UTC"], keep="last")
        .reset_index(drop=True)
    )
    st.session_state["verif_log_df"] = combined

    csv_str = combined.to_csv(index=False)
    try:
        FORECAST_LOG_PATH.write_text(csv_str, encoding="utf-8")
    except OSError:
        pass

    status = push_log_to_github_if_configured(
        csv_str, f"Auto-log fog forecast run {run_key} UTC"
    )
    st.session_state["last_logged_run_utc"] = run_key
    st.session_state["last_log_status"] = status
    return status


def assign_lead_bucket(lead_h: float) -> str:
    if lead_h <= 6.0:
        return "0–6 h"
    elif lead_h <= 24.0:
        return "6–24 h"
    elif lead_h <= 72.0:
        return "24–72 h"
    return ">72 h"


def compute_stratified_brier_verification(obs_df: pd.DataFrame) -> dict:
    """
    Computes Brier Score and Brier Skill Score separately for 0-6h, 6-24h, 24-72h, and >72h
    against (1) diurnal UTC-hour climatology and (2) latest-observation persistence.
    """
    log_df = st.session_state.get("verif_log_df")
    if log_df is None and FORECAST_LOG_PATH.exists():
        log_df = pd.read_csv(FORECAST_LOG_PATH)
    if log_df is None or log_df.empty or obs_df.empty:
        return {}

    df_l = log_df.copy()
    df_l["Valid_UTC"] = pd.to_datetime(df_l["Valid_UTC"])

    real_obs = obs_df[obs_df["Is_Interpolated"] == 0][["Datetime_UTC", "Fog_Label"]].rename(
        columns={"Datetime_UTC": "Valid_UTC", "Fog_Label": "Observed_Fog"}
    )
    merged = pd.merge(df_l, real_obs, on="Valid_UTC", how="inner")
    if merged.empty:
        return {}

    merged["Valid_Hour_UTC"] = merged["Valid_UTC"].dt.hour
    merged["Clim_Prob"] = merged["Valid_Hour_UTC"].map(HOURLY_CLIM_RATES_UTC).fillna(CLIMATOLOGICAL_FOG_RATE)
    merged["Lead_Bucket"] = merged["Lead_Hours"].apply(assign_lead_bucket)

    bucket_order = ["0–6 h", "6–24 h", "24–72 h", ">72 h"]
    summary_rows = []
    for bucket in bucket_order:
        sub = merged[merged["Lead_Bucket"] == bucket]
        if sub.empty:
            continue
        bs_model = float(np.mean((sub["Fog_Prob_Mean"] - sub["Observed_Fog"]) ** 2))
        bs_clim = float(np.mean((sub["Clim_Prob"] - sub["Observed_Fog"]) ** 2))
        bss_clim = 1.0 - (bs_model / bs_clim) if bs_clim > 0 else np.nan

        valid_pers = sub.dropna(subset=["Persistence_Fog_Prob"])
        if not valid_pers.empty:
            bs_pers = float(np.mean((valid_pers["Persistence_Fog_Prob"] - valid_pers["Observed_Fog"]) ** 2))
            bss_pers = 1.0 - (bs_model / bs_pers) if bs_pers > 0 else np.nan
        else:
            bs_pers, bss_pers = np.nan, np.nan

        summary_rows.append({
            "Lead_Horizon": bucket,
            "Verified_Pairs": len(sub),
            "Model_BS": round(bs_model, 4),
            "Diurnal_Clim_BS": round(bs_clim, 4),
            "BSS_vs_Diurnal_Clim": round(bss_clim, 4),
            "Persistence_BS": round(bs_pers, 4) if not np.isnan(bs_pers) else None,
            "BSS_vs_Persistence": round(bss_pers, 4) if not np.isnan(bss_pers) else None,
        })

    return {
        "lead_summary_df": pd.DataFrame(summary_rows),
        "paired_df": merged.sort_values(["Valid_UTC", "Run_UTC"], ascending=[False, False]),
    }


# ==============================================================================
# 6. CHART STYLING
# ==============================================================================
def style_ax(ax):
    ax.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors="white", which="both", labelsize=10)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.grid(True, color="white", alpha=0.12, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    for spine in ax.spines.values():
        spine.set_edgecolor("white")
        spine.set_alpha(0.3)


# ==============================================================================
# 7. SIDEBAR CONTROLS & IN-MEMORY EXECUTION
# ==============================================================================
with st.sidebar:
    st.header("🛰️ Live Station & Ensemble Settings")
    station_id = st.text_input("WMO Station ID", value=DEFAULT_STATION).strip()
    days_back = st.slider("Ogimet Live Lookback (Days)", 2, 14, 10)
    forecast_days = st.slider("ECMWF Forecast Horizon (Days)", 1, 10, 10)
    winter_only = st.checkbox("Enforce Nov 15 – Feb 29 Winter Filter", value=True)

    st.markdown("---")
    uploaded_json = st.file_uploader("Override Model JSON (optional)", type=["json"])
    (ML_ARTIFACT, THRESHOLD), json_name = load_repo_ml_artifact(uploaded_json)

    if ML_ARTIFACT is not None:
        st.success(f"✅ Model Loaded: `{json_name}` (Single-model cutoff ≥ {THRESHOLD:.2f})")
    else:
        st.error("❌ `amritsar_fog_forecast_results.json` not found in GitHub repo root.")

    refresh_btn = st.button("🔄 Refresh Live Forecast", type="primary", use_container_width=True)

st.title("🌫️ Amritsar (WMO 42071) Live Fog Forecast")
st.caption(
    "In-Memory Pipeline: **Ogimet Live SYNOP** + **51-Member ECMWF IFS Ensemble (`ecmwf_ifs025`)** "
    "→ **30-Feature Logistic Regression** (`+6h` nowcast held-out ROC-AUC: `0.9186`; skill degrades beyond `72h`)"
)

if ML_ARTIFACT is None:
    st.stop()

if refresh_btn:
    st.cache_data.clear()

now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

with st.spinner("Fetching live Ogimet observations & running 51-member ECMWF ensemble forecast..."):
    try:
        raw_ogimet = fetch_ogimet_in_memory(
            station=station_id,
            end_utc_iso=now_utc.isoformat(),
            ndays=int(days_back) + 1,
        )
    except RuntimeError as ogimet_err:
        st.error(f"🚨 **Live Ogimet Fetch Failed:** {ogimet_err}")
        st.stop()

    clean_obs = clean_ogimet_in_memory(raw_ogimet, apply_winter_filter=winter_only)

    try:
        forecast_out, members_out, obs_grid, diag = run_forecast_pipeline(
            clean_obs_df=clean_obs,
            artifact=ML_ARTIFACT,
            threshold=THRESHOLD,
            lat=LAT,
            lon=LON,
            forecast_days=forecast_days,
            run_utc=now_utc,
        )
        log_status = auto_log_forecast_run(forecast_out, obs_grid, now_utc)
    except Exception as err:
        st.error(f"Forecast pipeline error: {err}")
        st.stop()

# ==============================================================================
# 8. FORECAST OUTPUTS (SAME-SLOT ALERTS, DIAGNOSTICS, CHARTS & TABLES)
# ==============================================================================
if not obs_grid.empty:
    real_obs_only = obs_grid[obs_grid["Is_Interpolated"] == 0]
    latest_obs = real_obs_only.iloc[-1] if not real_obs_only.empty else obs_grid.iloc[-1]
    dry_haze_count = int(clean_obs["Dry_Haze_Flag"].sum()) if "Dry_Haze_Flag" in clean_obs.columns else 0
    st.info(
        f"📡 **Latest Real Ogimet Obs ({latest_obs['Datetime_UTC']:%Y-%m-%d %H:%M UTC}):** "
        f"`T={latest_obs['T']:.1f}°C` | `Td={latest_obs['Td']:.1f}°C` | `RH={latest_obs['Hr']:.0f}%` | "
        f"`Wind={latest_obs['ff']:.2f} m/s` | `Vis={latest_obs['Vis']:.0f} m`  |  "
        f"**Ensemble Schema:** `{diag['n_members']}` members | Native Vis: `{diag['has_native_vis']}` | "
        f"Substituted Vis steps/member: `{diag['avg_vis_substituted_per_member']}` | Dry-haze excluded: `{dry_haze_count}`"
    )
else:
    st.warning("⚠️ No active winter-window Ogimet rows found for this date; running pure 51-member ECMWF ensemble.")

# Pull peak probability AND peak agreement from the EXACT SAME time slot row (Fix #1)
peak_idx = int(forecast_out["Fog_Prob_Mean"].idxmax())
peak_row = forecast_out.loc[peak_idx]
peak_prob = float(peak_row["Fog_Prob_Mean"])
peak_slot_agree = float(peak_row["Members_Alert_Pct"])
peak_time_ist = peak_row["Valid_IST"].strftime("%b %d %H:%M IST")
peak_tier = str(peak_row["Risk_Tier"])
total_fog_hrs = int(forecast_out["Fog_Alert"].sum() * 3)

nowcast_row = forecast_out.iloc[0]
nowcast_prob = float(nowcast_row["Fog_Prob_Mean"])
nowcast_valid_ist = nowcast_row["Valid_IST"].strftime("%b %d %H:%M IST")

if peak_tier == "HIGH FOG RISK":
    st.error(
        f"🔴 **HIGH FOG RISK ALERT:** Peak 51-member probability reaches **{peak_prob*100:.1f}%** "
        f"with **{peak_slot_agree:.0f}%** member consensus at **{peak_time_ist}** (**{total_fog_hrs} fog alert hours**)."
    )
elif peak_tier == "MODERATE FOG (ALERT)":
    st.warning(
        f"🟡 **MODERATE FOG ADVISORY:** Ensemble signal reaches **{peak_prob*100:.1f}%** "
        f"(**{peak_slot_agree:.0f}%** member consensus) at **{peak_time_ist}** (**{total_fog_hrs} fog alert hours**)."
    )
else:
    st.success(
        f"🟢 **CLEAR / LOW FOG RISK:** Peak 51-member probability is **{peak_prob*100:.1f}%** "
        f"(**{peak_slot_agree:.0f}%** member consensus at **{peak_time_ist}**)."
    )

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    f"Next +6h Nowcast ({nowcast_valid_ist})",
    f"{nowcast_prob*100:.1f}%",
    f"Alert = {int(nowcast_row['Fog_Alert'])} ({nowcast_row['Risk_Tier']})",
)
k2.metric("Peak Slot Ensemble Prob", f"{peak_prob*100:.1f}%", f"At {peak_time_ist}")
k3.metric("Peak Slot Member Agreement", f"{peak_slot_agree:.0f}%", f"Same-slot consensus ≥ {THRESHOLD:.2f}")
k4.metric(f"Forecast Fog Hours ({forecast_days}d)", f"{total_fog_hrs} hrs", f"Slots ≥ {THRESHOLD:.2f}")

tab_charts, tab_tables, tab_verif = st.tabs([
    "📈 Ensemble Probability & Weather Charts",
    "📋 Daily & 3-Hourly Forecast Tables",
    "🎯 Auto-Log & Stratified Brier Skill Score",
])

with tab_charts:
    st.markdown("#### 51-Member ECMWF Ensemble ML Fog Probability & Consensus (`Valid_IST`)")
    fig, ax = plt.subplots(figsize=(12, 4.2))
    fig.patch.set_alpha(0)
    style_ax(ax)

    for col in members_out.columns:
        ax.plot(
            forecast_out["Valid_IST"],
            members_out[col] * 100.0,
            color="#f43f5e",
            linewidth=0.45,
            alpha=0.12,
        )

    ax.fill_between(
        forecast_out["Valid_IST"],
        forecast_out["Fog_Prob_P10"] * 100.0,
        forecast_out["Fog_Prob_P90"] * 100.0,
        color="#f43f5e",
        alpha=0.22,
        label="51-Member P10–P90 Spread",
    )
    ax.plot(
        forecast_out["Valid_IST"],
        forecast_out["Fog_Prob_Mean"] * 100.0,
        color="#fb7185",
        linewidth=2.4,
        label="Ensemble Mean Fog Probability (%)",
    )
    ax.plot(
        forecast_out["Valid_IST"],
        forecast_out["Members_Alert_Pct"],
        color="#38bdf8",
        linewidth=1.6,
        linestyle=":",
        label=f"% Members Triggering Fog (≥ {THRESHOLD:.2f})",
    )
    ax.axhline(
        THRESHOLD * 100.0,
        color="#eab308",
        linestyle="--",
        label=f"Single-Model Cutoff ({THRESHOLD*100:.0f}%)",
    )
    # Mark +72h extended horizon boundary
    h72_rows = forecast_out[forecast_out["Lead_Hours"] >= 72.0]
    if not h72_rows.empty:
        ax.axvline(
            h72_rows.iloc[0]["Valid_IST"],
            color="#94a3b8",
            linestyle="-.",
            alpha=0.8,
            label="+72h Extended Horizon (Lower Skill)",
        )
    ax.set_ylabel("Probability / Agreement (%)", weight="bold")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", framealpha=0.15, labelcolor="white")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🌡️ Input Temperature & Dew Point (`Weather_IST`)")
        fig_t, ax_t = plt.subplots(figsize=(6.5, 3.5))
        fig_t.patch.set_alpha(0)
        style_ax(ax_t)
        ax_t.plot(forecast_out["Weather_IST"], forecast_out["T"], color="#f97316", linewidth=2, label="Temp (°C)")
        ax_t.plot(forecast_out["Weather_IST"], forecast_out["Td"], color="#38bdf8", linewidth=1.8, linestyle="--", label="Dew Point (°C)")
        ax_t.set_ylabel("°C", weight="bold")
        ax_t.legend(loc="upper right", framealpha=0.15, labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig_t, clear_figure=True)

    with c2:
        st.markdown("#### 💨 Input Relative Humidity & Wind Speed (`Weather_IST`)")
        fig_w, ax_w = plt.subplots(figsize=(6.5, 3.5))
        fig_w.patch.set_alpha(0)
        style_ax(ax_w)
        ax_w.plot(forecast_out["Weather_IST"], forecast_out["Hr"], color="#10b981", linewidth=2, label="RH (%)")
        ax_w.axhline(92, color="#10b981", linestyle=":", alpha=0.7, label="High RH (92%)")
        ax_w2 = ax_w.twinx()
        ax_w2.plot(forecast_out["Weather_IST"], forecast_out["ff"], color="#eab308", linewidth=1.8, linestyle="--", label="Wind (m/s)")
        ax_w2.tick_params(colors="#eab308", labelsize=9)
        ax_w2.set_ylabel("Wind (m/s)", color="#eab308", weight="bold")
        ax_w.set_ylabel("RH (%)", color="#10b981", weight="bold")
        ax_w.set_ylim(0, 105)
        plt.tight_layout()
        st.pyplot(fig_w, clear_figure=True)

with tab_tables:
    st.markdown("#### 📅 Daily Fog Forecast Summary (IST — Morning Fog Rule & Same-Slot Peak)")
    forecast_out["Date_IST"] = forecast_out["Valid_IST"].dt.date
    forecast_out["Hour_IST"] = forecast_out["Valid_IST"].dt.hour

    daily_rows = []
    for date_val, grp in forecast_out.groupby("Date_IST", sort=True):
        # Morning window: 04:00 to 10:00 IST (05:30 & 08:30 IST synoptic slots)
        morn_mask = grp["Hour_IST"].between(4, 10)
        morn_members = members_out.loc[grp.index[morn_mask]]
        if not morn_members.empty:
            # Probability that a member forecasts fog in >=2 slots (or >=1 if only 1 morning slot present)
            req_slots = min(2, len(morn_members))
            morning_fog_event_prob = float(((morn_members >= THRESHOLD).sum(axis=0) >= req_slots).mean())
        else:
            morning_fog_event_prob = np.nan

        day_peak_idx = int(grp["Fog_Prob_Mean"].idxmax())
        day_peak_row = grp.loc[day_peak_idx]
        p_max = float(day_peak_row["Fog_Prob_Mean"])
        a_max = float(day_peak_row["Members_Alert_Pct"])

        daily_rows.append({
            "Date_IST": date_val,
            "Morning_Fog_Event_Prob (04–10 IST)": round(morning_fog_event_prob, 4) if not np.isnan(morning_fog_event_prob) else None,
            "Peak_Slot_Mean_Prob": round(p_max, 4),
            "Peak_Slot_Agree_Pct": round(a_max, 1),
            "Peak_Slot_Time_IST": day_peak_row["Valid_IST"].strftime("%H:%M"),
            "Fog_Alert_Hours": int(grp["Fog_Alert"].sum() * 3),
            "Min_Input_Temp_C": round(float(grp["T"].min()), 2),
            "Min_Input_Spread_C": round(float(grp["T-Td"].min()), 2),
            "Mean_Input_Wind_ms": round(float(grp["ff"].mean()), 2),
            "Daily_Outlook": classify_fog_tier_same_slot(p_max, a_max, THRESHOLD),
        })
    daily_summary = pd.DataFrame(daily_rows)
    st.dataframe(daily_summary, use_container_width=True, hide_index=True)

    st.markdown("#### 🕒 3-Hourly Synoptic Forecast Output (`Valid_IST` = Target, `Weather_IST` = Input)")
    display_cols = [
        "Valid_IST", "Weather_IST", "Lead_Hours", "Horizon_Skill", "Source",
        "Fog_Prob_P10", "Fog_Prob_Mean", "Fog_Prob_Median", "Fog_Prob_P90",
        "Members_Alert_Pct", "Fog_Alert", "Risk_Tier",
        "T", "Td", "T-Td", "Hr", "ff", "P",
    ]
    st.dataframe(forecast_out[display_cols], use_container_width=True, hide_index=True)

with tab_verif:
    st.markdown("#### 🎯 Automatic Forecast Logging & Lead-Time Stratified Brier Skill Score (BSS)")
    st.caption(
        f"Log Status: **{log_status}**  |  "
        "Scores verified runs by lead horizon (`0–6 h`, `6–24 h`, `24–72 h`, `>72 h`) against "
        "both **UTC-Hour Diurnal Climatology** and **Latest-Observation Persistence**."
    )

    verif_stats = compute_stratified_brier_verification(obs_grid)
    if verif_stats and not verif_stats["lead_summary_df"].empty:
        st.dataframe(verif_stats["lead_summary_df"], use_container_width=True, hide_index=True)
        with st.expander("View Paired Forecast vs. Observed Records"):
            st.dataframe(verif_stats["paired_df"], use_container_width=True, hide_index=True)
    else:
        st.info(
            "Current forecast run has been automatically logged. Once new Ogimet SYNOP reports arrive "
            "for these valid times, lead-stratified Brier Skill Scores will populate automatically."
        )
