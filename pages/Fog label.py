import base64
import io
import json
import os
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
    page_title="Amritsar (42071) Hybrid LWC-Gultepe & ML Fog Forecast",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 1. REPO-RELATIVE PATHS & CONSTANTS
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parent
MODEL_JSON_PATH = REPO_ROOT / "amritsar_fog_forecast_results.json"
CLIM_CSV_PATH = REPO_ROOT / "amritsar_month_hour_climatology.csv"
FORECAST_LOG_PATH = REPO_ROOT / "forecast_verification_log.csv"

DEFAULT_STATION = "42071"
LAT = 31.6340
LON = 74.8723
SYNOPTIC_HOURS_UTC = {0, 3, 6, 9, 12, 15, 18, 21}
CLIMATOLOGICAL_FOG_RATE = 0.4651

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

TIER_SEVERITY = {
    "CLEAR / LOW RISK": 0,
    "FOG WATCH": 1,
    "MODERATE FOG (ALERT)": 2,
    "HIGH FOG RISK": 3,
}

VIS_SEVERITY_RANK = {
    "No Fog (≥1000 m)": 0,
    "Shallow Fog (500–1000 m)": 1,
    "Moderate Fog (200–500 m)": 2,
    "Dense Fog (50–200 m)": 3,
    "Very Dense Fog (<50 m)": 4,
}

DEFAULT_MONTH_HOUR_CLIM = {
    (11, 0): 0.24, (11, 3): 0.26, (11, 6): 0.08, (11, 9): 0.02,
    (11, 12): 0.02, (11, 15): 0.06, (11, 18): 0.12, (11, 21): 0.18,
    (12, 0): 0.54, (12, 3): 0.56, (12, 6): 0.26, (12, 9): 0.08,
    (12, 12): 0.07, (12, 15): 0.18, (12, 18): 0.34, (12, 21): 0.46,
    (1, 0): 0.62, (1, 3): 0.64, (1, 6): 0.34, (1, 9): 0.12,
    (1, 12): 0.10, (1, 15): 0.22, (1, 18): 0.40, (1, 21): 0.52,
    (2, 0): 0.28, (2, 3): 0.30, (2, 6): 0.10, (2, 9): 0.02,
    (2, 12): 0.02, (2, 15): 0.05, (2, 18): 0.12, (2, 21): 0.20,
}


@st.cache_resource
def load_month_hour_climatology() -> dict:
    if CLIM_CSV_PATH.exists():
        df_c = pd.read_csv(CLIM_CSV_PATH)
        if {"Month", "Hour_UTC", "Clim_Fog_Rate"}.issubset(df_c.columns):
            return {
                (int(r.Month), int(r.Hour_UTC)): float(r.Clim_Fog_Rate)
                for r in df_c.itertuples()
            }
    return DEFAULT_MONTH_HOUR_CLIM


MONTH_HOUR_CLIM = load_month_hour_climatology()


# ==============================================================================
# 2. HYBRID THERMODYNAMIC LWC + GULTEPE & MILBRANDT (2009) RH VISIBILITY ENGINE
# ==============================================================================
def compute_gultepe_hybrid_visibility(
    T: np.ndarray,
    Td: np.ndarray,
    RH: np.ndarray,
    P_hpa: np.ndarray,
    ws_ms: np.ndarray,
    nd_cm3: float = 350.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculates horizontal visibility (meters) and diagnosed LWC (g m^-3):
    1. Diagnoses near-surface condensed LWC from T, Td, P, and wind mixing when
       T - Td <= 0.5 C and RH >= 96%, then applies Gultepe et al. (2006) Eq. 27:
           VIS_km = 1.002 / (LWC * Nd)^0.6473  (with polluted continental Nd = 350 cm^-3)
    2. Falls back to Gultepe & Milbrandt (2009) 5th-percentile low-visibility RH curve:
           VIS_km = -0.000114 * RH^2.7 + 27.45
       whenever LWC < 0.005 g m^-3.
    """
    T_arr = np.asarray(T, dtype=float)
    Td_arr = np.asarray(Td, dtype=float)
    rh_arr = np.clip(np.asarray(RH, dtype=float), 1.0, 100.0)
    p_arr = np.asarray(P_hpa, dtype=float)
    ws_arr = np.asarray(ws_ms, dtype=float)

    spread = np.maximum(T_arr - Td_arr, 0.0)
    T_k = T_arr + 273.15

    # Moist air density (kg/m^3) and Clausius-Clapeyron saturation slope (dq_s / dT)
    rho_air = (p_arr * 100.0) / (287.05 * T_k)
    e_s = 6.112 * np.exp((17.67 * T_arr) / (T_arr + 243.5))  # hPa
    q_s = 0.622 * e_s / np.maximum(p_arr - e_s, 1.0)
    dq_dT = q_s * (4302.645 / ((T_arr + 243.5) ** 2))  # kg/kg per K

    # Condensed LWC (g/m^3) when T - Td <= 0.5 C and RH >= 96%, damped by turbulent wind > 2.5 m/s
    cond_excess_K = np.maximum(0.5 - spread, 0.0)
    wind_damping = np.where(ws_arr > 2.5, np.exp(-0.5 * (ws_arr - 2.5)), 1.0)
    lwc_gm3 = np.where(
        (rh_arr >= 96.0) & (spread <= 0.5),
        rho_air * dq_dT * cond_excess_K * 1000.0 * wind_damping,
        0.0,
    )
    lwc_gm3 = np.clip(lwc_gm3, 0.0, 0.5)

    # 1. Gultepe et al. (2006) Eq. 27 (valid for 0.005 < LWC < 0.5 g m^-3)
    lwc_safe = np.maximum(lwc_gm3, 1e-4)
    vis_eq27_m = 1000.0 * (1.002 / np.power(lwc_safe * nd_cm3, 0.6473))

    # 2. Gultepe & Milbrandt (2009) 5% low-visibility percentile RH fallback
    vis_rh5_km = np.maximum(-0.000114 * np.power(rh_arr, 2.7) + 27.45, 0.05)
    vis_rh5_m = vis_rh5_km * 1000.0

    vis_m = np.where(lwc_gm3 >= 0.005, np.minimum(vis_eq27_m, vis_rh5_m), vis_rh5_m)
    return np.clip(vis_m, 50.0, 10000.0), lwc_gm3


def classify_visibility_fog_condition(
    vis_m: float,
    t_c: float,
    td_c: float,
    rh_pct: float,
    ws_ms: float,
    prec_mmh: float = 0.0,
) -> tuple[int, str]:
    """
    Evaluates physical radiation-fog conditions alongside calculated hybrid visibility:
      - Calculated Visibility <= 1000 m
      - Near-saturation dew-point spread (T - Td <= 2.0 C)
      - High relative humidity (RH >= 90%)
      - Light boundary-layer wind (ff <= 2.5 m/s)
      - No active heavy rain scavenging (Prec < 0.1 mm/h)
    """
    spread = max(t_c - td_c, 0.0)
    is_fog = (
        (vis_m <= 1000.0)
        and (spread <= 2.0)
        and (rh_pct >= 90.0)
        and (ws_ms <= 2.5)
        and (prec_mmh < 0.1)
    )
    if not is_fog:
        return 0, "No Fog (≥1000 m)"
    if vis_m <= 50.0:
        return 1, "Very Dense Fog (<50 m)"
    if vis_m < 200.0:
        return 1, "Dense Fog (50–200 m)"
    if vis_m < 500.0:
        return 1, "Moderate Fog (200–500 m)"
    return 1, "Shallow Fog (500–1000 m)"


# ==============================================================================
# 3. IN-MEMORY OGIMET SYNOP FETCHER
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
# 4. IN-MEMORY DOMAIN CLEANING & QC PIPELINE
# ==============================================================================
def parse_precip_hourly_rate(prec_series: pd.Series) -> pd.Series:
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
    if ds_raw is None or ds_raw.empty:
        return pd.DataFrame()

    ds = ds_raw.copy()
    ds["Datetime_UTC"] = pd.to_datetime(
        ds["Date_UTC"].astype(str) + " " + ds["Time_UTC"].astype(str),
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    ds = ds.dropna(subset=["Datetime_UTC"]).copy()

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

    daily_ds["Prec_mm"] = parse_precip_hourly_rate(daily_ds["Prec"]).fillna(0.0)

    numeric_cols = ["T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ff", "P", "Vis"]
    for col in numeric_cols:
        if col in daily_ds.columns:
            daily_ds[col] = pd.to_numeric(daily_ds[col], errors="coerce")

    daily_ds = daily_ds.sort_values("Datetime_UTC").reset_index(drop=True)

    ddd_upper = daily_ds["ddd"].astype(str).str.strip().str.upper()
    is_calm = ddd_upper == "CAL"
    daily_ds.loc[is_calm, "ff"] = daily_ds.loc[is_calm, "ff"].fillna(0.0)

    daily_ds["ddd_clean"] = ddd_upper.where(ddd_upper.isin(WIND_DIR_MAP.keys()), np.nan)
    daily_ds["ddd_clean"] = daily_ds["ddd_clean"].ffill().bfill()
    daily_ds["Wind_Deg"] = daily_ds["ddd_clean"].map(WIND_DIR_MAP).fillna(270.0)

    daily_ds["T"] = daily_ds["T"].where((daily_ds["T"] >= -5.0) & (daily_ds["T"] <= 40.0), np.nan)
    daily_ds["Td"] = daily_ds["Td"].where((daily_ds["Td"] >= -10.0) & (daily_ds["Td"] <= 30.0), np.nan)
    daily_ds["Hr"] = daily_ds["Hr"].where((daily_ds["Hr"] >= 20.0) & (daily_ds["Hr"] <= 100.0), np.nan)
    daily_ds["ff"] = daily_ds["ff"].where((daily_ds["ff"] >= 0.0) & (daily_ds["ff"] <= 90.0), np.nan)
    daily_ds["P"] = daily_ds["P"].where((daily_ds["P"] >= 980.0) & (daily_ds["P"] <= 1035.0), np.nan)

    drop_cols = ["ddd", "Prec", "Time_UTC", "Date_UTC", "Nt", "Nh", "ddd_clean", "Unnamed: 0"]
    daily_ds = daily_ds.drop(columns=[c for c in drop_cols if c in daily_ds.columns])

    daily_ds["Vis"] = daily_ds["Vis"] * 1000.0
    daily_ds["ff"] = daily_ds["ff"] / 3.6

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

    daily_ds["Vis"] = pd.to_numeric(daily_ds["Vis"], errors="coerce")
    daily_ds = daily_ds.dropna(subset=["Vis"]).copy()

    daily_ds["Fog_Label"] = (daily_ds["Vis"] <= 1000.0).astype(int)
    daily_ds["Verified_Fog"] = ((daily_ds["Vis"] <= 1000.0) & (daily_ds["T-Td"] <= 2.0)).astype(int)
    daily_ds["Dry_Haze_Flag"] = ((daily_ds["Vis"] <= 1000.0) & (daily_ds["T-Td"] > 2.0)).astype(int)

    daily_ds = (
        daily_ds.sort_values("Datetime_UTC")
        .drop_duplicates(subset=["Datetime_UTC"], keep="last")
        .reset_index(drop=True)
    )
    return daily_ds


# ==============================================================================
# 5. REPO MODEL ARTIFACT & 51-MEMBER ECMWF ENSEMBLE FORECASTING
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

    obs["Prec_mm"] = pd.to_numeric(obs["Prec_mm"], errors="coerce").fillna(0.0)
    obs["T-Td"] = (obs["T"] - obs["Td"]).clip(lower=0.0)
    obs["Fog_Label"] = (obs["Vis"] <= 1000.0).astype(int)
    obs["Verified_Fog"] = ((obs["Vis"] <= 1000.0) & (obs["T-Td"] <= 2.0)).astype(int)
    obs["Is_Observed"] = 1
    return obs


def build_hybrid_member_features(
    obs_df: pd.DataFrame,
    member_fcst_df: pd.DataFrame,
    nd_cm3: float = 350.0,
):
    """
    Merges anchored live observations with one ensemble member's forecast,
    calculates visibility using the Hybrid Thermodynamic LWC (Gultepe Eq. 27)
    + Gultepe & Milbrandt (2009) 5% percentile RH fallback, and builds all 30 features.
    """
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

    # Compute Hybrid Gultepe Eq. 27 LWC + 5% RH visibility across all rows for diagnostics/alerts
    hybrid_vis_m, diagnosed_lwc = compute_gultepe_hybrid_visibility(
        T=g["T"].to_numpy(),
        Td=g["Td"].to_numpy(),
        RH=g["Hr"].to_numpy(),
        P_hpa=g["P"].to_numpy(),
        ws_ms=g["ff"].to_numpy(),
        nd_cm3=nd_cm3,
    )
    g["LWC_gm3"] = diagnosed_lwc

    # Substitute missing NWP visibility with Hybrid Gultepe visibility while preserving real station Vis
    vis_missing_mask = g["Vis"].isna()
    n_vis_substituted = int(vis_missing_mask.sum())
    if n_vis_substituted > 0:
        g["Vis"] = g["Vis"].fillna(pd.Series(hybrid_vis_m, index=g.index))

    g["Prec_mm"] = pd.to_numeric(g["Prec_mm"], errors="coerce").fillna(0.0)
    g["T-Td"] = (g["T"] - g["Td"]).clip(lower=0.0)
    g["Fog_Label"] = (g["Vis"] <= 1000.0).astype(int)

    g["Wind_sin"] = np.sin(np.deg2rad(g["Wind_Deg"]))
    g["Wind_cos"] = np.cos(np.deg2rad(g["Wind_Deg"]))

    hour = g["Datetime_UTC"].dt.hour
    doy = g["Datetime_UTC"].dt.dayofyear
    g["Hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    g["Hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    g["Season_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    g["Season_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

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
    if prob >= 0.70 and member_pct >= 65.0:
        return "HIGH FOG RISK"
    elif prob >= threshold or member_pct >= 50.0:
        return "MODERATE FOG (ALERT)"
    elif prob >= 0.25 or member_pct >= 25.0:
        return "FOG WATCH"
    return "CLEAR / LOW RISK"


def horizon_window_tag(lead_hours: float) -> str:
    if lead_hours <= 6.0:
        return "0–6 h (Obs-Anchored)"
    elif lead_hours <= 24.0:
        return "6–24 h (Day 1)"
    elif lead_hours <= 72.0:
        return "24–72 h (Days 2–3)"
    return ">72 h (Extended)"


def run_forecast_pipeline(
    clean_obs_df: pd.DataFrame,
    artifact: dict,
    threshold: float,
    lat: float,
    lon: float,
    forecast_days: int,
    run_utc: datetime,
    nd_cm3: float = 350.0,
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
    member_vis_dict = {}
    member_lwc_dict = {}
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

        feat_m, n_sub = build_hybrid_member_features(obs_3h, m_raw_df, nd_cm3=nd_cm3)
        total_vis_substituted += n_sub
        if hybrid_timeline is None:
            hybrid_timeline = feat_m[["Datetime_UTC", "Is_Observed", "Is_Interpolated"]].copy()

        col_label = "Fog_Prob_control" if m_key == "control" else f"Fog_Prob{m_key}"
        member_probs[col_label] = predict_from_artifact(feat_m, artifact)
        member_vis_dict[m_key] = feat_m["Vis"].to_numpy()
        member_lwc_dict[m_key] = feat_m["LWC_gm3"].to_numpy()

    probs_df = pd.DataFrame(member_probs)
    vis_members_df = pd.DataFrame(member_vis_dict)
    lwc_members_df = pd.DataFrame(member_lwc_dict)

    t_cols = [t_map[k] for k in member_keys]
    td_cols = [td_map[k] for k in member_keys]
    rh_cols = [rh_map[k] for k in member_keys]
    ff_cols = [ff_map[k] for k in member_keys]
    pr_cols = [pr_map[k] for k in member_keys]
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
            "Prec_mm": future_ens[pr_cols].mean(axis=1),
        })
        obs_weather = obs_3h[["Datetime_UTC", "T", "Td", "Hr", "ff", "P", "Prec_mm"]].copy()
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
            "Prec_mm": raw_ens[pr_cols].mean(axis=1),
        })

    source_labels = np.where(
        hybrid_timeline["Is_Observed"] == 1,
        np.where(hybrid_timeline["Is_Interpolated"] == 1, "OBS_INTERP", "LIVE_OBS (Ogimet)"),
        "ECMWF_51_ENS",
    )

    valid_utc = hybrid_timeline["Datetime_UTC"] + pd.Timedelta(hours=6)
    run_ts_naive = pd.Timestamp(run_utc).tz_localize(None)
    lead_hours = (valid_utc - run_ts_naive).dt.total_seconds().div(3600.0).round(1)

    vis_mean_arr = vis_members_df.mean(axis=1).to_numpy()
    vis_p10_arr = vis_members_df.quantile(0.10, axis=1).to_numpy()
    vis_p90_arr = vis_members_df.quantile(0.90, axis=1).to_numpy()
    lwc_mean_arr = lwc_members_df.mean(axis=1).to_numpy()

    # Evaluate physical visibility + meteorological fog conditions at each input timestamp
    vis_alerts = []
    vis_regimes = []
    for v_m, t_c, td_c, rh_p, w_s, pr_m in zip(
        vis_mean_arr,
        weather_merged["T"].to_numpy(),
        weather_merged["Td"].to_numpy(),
        weather_merged["Hr"].to_numpy(),
        weather_merged["ff"].to_numpy(),
        weather_merged["Prec_mm"].to_numpy(),
    ):
        v_flag, v_label = classify_visibility_fog_condition(v_m, t_c, td_c, rh_p, w_s, pr_m)
        vis_alerts.append(v_flag)
        vis_regimes.append(v_label)

    forecast_df = pd.DataFrame({
        "Input_UTC": hybrid_timeline["Datetime_UTC"],
        "Weather_IST": hybrid_timeline["Datetime_UTC"] + pd.Timedelta(hours=5, minutes=30),
        "Valid_UTC": valid_utc,
        "Valid_IST": valid_utc + pd.Timedelta(hours=5, minutes=30),
        "Lead_Hours": lead_hours,
        "Horizon_Window": [horizon_window_tag(lh) for lh in lead_hours],
        "Source": source_labels,
        "T": weather_merged["T"].round(2),
        "Td": weather_merged["Td"].round(2),
        "T-Td": (weather_merged["T"] - weather_merged["Td"]).round(2),
        "Hr": weather_merged["Hr"].round(1),
        "ff": weather_merged["ff"].round(2),
        "P": weather_merged["P"].round(1),
        "Prec_mmh": weather_merged["Prec_mm"].round(2),
        "LWC_Mean_gm3": np.round(lwc_mean_arr, 4),
        "Vis_P10_m": np.round(vis_p10_arr, 0),
        "Vis_Mean_m": np.round(vis_mean_arr, 0),
        "Vis_P90_m": np.round(vis_p90_arr, 0),
        "Vis_Fog_Alert": vis_alerts,
        "Vis_Fog_Category": vis_regimes,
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
        "nd_cm3": nd_cm3,
        "avg_vis_substituted_per_member": round(total_vis_substituted / max(len(member_keys), 1), 1),
        **api_schema_info,
    }
    return forecast_out, members_out, obs_3h, diagnostics


# ==============================================================================
# 6. CRASH-PROOF, READ-THEN-MERGE GITHUB LOGGING & STRATIFIED VERIFICATION
# ==============================================================================
def get_github_log_config() -> tuple[str, str, str]:
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    gh_repo = os.environ.get("GITHUB_REPO", "")
    gh_path = os.environ.get("GITHUB_LOG_PATH", "forecast_verification_log.csv")
    try:
        if "GITHUB_TOKEN" in st.secrets:
            gh_token = str(st.secrets["GITHUB_TOKEN"])
        if "GITHUB_REPO" in st.secrets:
            gh_repo = str(st.secrets["GITHUB_REPO"])
        if "GITHUB_LOG_PATH" in st.secrets:
            gh_path = str(st.secrets["GITHUB_LOG_PATH"])
    except Exception:
        pass
    return gh_token, gh_repo, gh_path


def fetch_github_log_and_sha(gh_token: str, gh_repo: str, gh_path: str) -> tuple[pd.DataFrame, str | None]:
    if not gh_token or not gh_repo:
        return pd.DataFrame(), None

    api_url = f"https://api.github.com/repos/{gh_repo}/contents/{gh_path}"
    headers = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
    }
    resp = requests.get(api_url, headers=headers, timeout=15)
    if resp.status_code != 200:
        return pd.DataFrame(), None

    payload = resp.json()
    sha = payload.get("sha")
    if payload.get("content"):
        raw_csv = base64.b64decode(payload["content"]).decode("utf-8")
        return pd.read_csv(io.StringIO(raw_csv)), sha
    if payload.get("download_url"):
        dl = requests.get(payload["download_url"], headers=headers, timeout=15)
        if dl.status_code == 200 and dl.text.strip():
            return pd.read_csv(io.StringIO(dl.text)), sha
    return pd.DataFrame(), sha


def sync_forecast_log(forecast_df: pd.DataFrame, obs_df: pd.DataFrame, run_utc: datetime) -> str:
    cycle_ts = pd.Timestamp(run_utc).tz_localize(None).floor("6h")
    cycle_key = cycle_ts.strftime("%Y-%m-%d %H:%M")

    if st.session_state.get("last_logged_cycle_utc") == cycle_key:
        return st.session_state.get("last_log_status", f"Cycle {cycle_key} UTC already logged.")

    last_obs_fog = (
        int(obs_df[obs_df["Is_Interpolated"] == 0].iloc[-1]["Verified_Fog"])
        if (not obs_df.empty and (obs_df["Is_Interpolated"] == 0).any())
        else np.nan
    )

    new_rows = forecast_df[
        [
            "Valid_UTC", "Valid_IST", "Lead_Hours", "Source",
            "Vis_Mean_m", "LWC_Mean_gm3", "Vis_Fog_Alert",
            "Fog_Prob_Mean", "Members_Alert_Pct", "Fog_Alert",
        ]
    ].copy()
    new_rows.insert(0, "Run_Cycle_UTC", cycle_key)
    new_rows["Persistence_Fog_Prob"] = last_obs_fog

    frames = []
    gh_token, gh_repo, gh_path = get_github_log_config()
    remote_df, remote_sha = fetch_github_log_and_sha(gh_token, gh_repo, gh_path)
    if not remote_df.empty:
        frames.append(remote_df)
    if "verif_log_df" in st.session_state and not st.session_state["verif_log_df"].empty:
        frames.append(st.session_state["verif_log_df"])
    elif FORECAST_LOG_PATH.exists():
        frames.append(pd.read_csv(FORECAST_LOG_PATH))
    frames.append(new_rows)

    combined = pd.concat(frames, ignore_index=True)
    if "Run_UTC" in combined.columns and "Run_Cycle_UTC" in combined.columns:
        combined["Run_Cycle_UTC"] = combined["Run_Cycle_UTC"].fillna(combined["Run_UTC"])
        combined = combined.drop(columns=["Run_UTC"])

    combined = combined.drop_duplicates(subset=["Run_Cycle_UTC", "Valid_UTC"], keep="last").reset_index(drop=True)
    st.session_state["verif_log_df"] = combined

    csv_str = combined.to_csv(index=False)
    try:
        FORECAST_LOG_PATH.write_text(csv_str, encoding="utf-8")
    except OSError:
        pass

    if gh_token and gh_repo:
        api_url = f"https://api.github.com/repos/{gh_repo}/contents/{gh_path}"
        headers = {
            "Authorization": f"Bearer {gh_token}",
            "Accept": "application/vnd.github+json",
        }
        payload = {
            "message": f"Log fog forecast cycle {cycle_key} UTC",
            "content": base64.b64encode(csv_str.encode("utf-8")).decode("ascii"),
        }
        if remote_sha:
            payload["sha"] = remote_sha
        put_resp = requests.put(api_url, headers=headers, json=payload, timeout=20)
        if put_resp.status_code in (200, 201):
            status = f"Synced to GitHub `{gh_repo}/{gh_path}` (cycle `{cycle_key} UTC`)"
        else:
            status = f"Saved in session (GitHub sync returned HTTP {put_resp.status_code})"
    else:
        status = "Saved in session/local CSV (configure GITHUB_TOKEN & GITHUB_REPO in secrets for permanent storage)"

    st.session_state["last_logged_cycle_utc"] = cycle_key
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
    log_df = st.session_state.get("verif_log_df")
    if log_df is None and FORECAST_LOG_PATH.exists():
        log_df = pd.read_csv(FORECAST_LOG_PATH)
    if log_df is None or log_df.empty or obs_df.empty:
        return {}

    df_l = log_df.copy()
    df_l["Valid_UTC"] = pd.to_datetime(df_l["Valid_UTC"])

    real_obs = obs_df[obs_df["Is_Interpolated"] == 0][["Datetime_UTC", "Verified_Fog"]].rename(
        columns={"Datetime_UTC": "Valid_UTC", "Verified_Fog": "Observed_Fog"}
    )
    merged = pd.merge(df_l, real_obs, on="Valid_UTC", how="inner")
    if merged.empty:
        return {}

    merged["Clim_Prob"] = [
        MONTH_HOUR_CLIM.get((ts.month, ts.hour), 0.30) for ts in merged["Valid_UTC"]
    ]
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

        same_pers = sub.dropna(subset=["Persistence_Fog_Prob"])
        if not same_pers.empty:
            bs_model_pers = float(np.mean((same_pers["Fog_Prob_Mean"] - same_pers["Observed_Fog"]) ** 2))
            bs_pers = float(np.mean((same_pers["Persistence_Fog_Prob"] - same_pers["Observed_Fog"]) ** 2))
            bss_pers = 1.0 - (bs_model_pers / bs_pers) if bs_pers > 0 else np.nan
        else:
            bs_pers, bss_pers = np.nan, np.nan

        summary_rows.append({
            "Lead_Horizon": bucket,
            "Verified_Pairs": len(sub),
            "Distinct_Valid_Days": int(sub["Valid_UTC"].dt.date.nunique()),
            "Model_BS": round(bs_model, 4),
            "Month_Hour_Clim_BS": round(bs_clim, 4),
            "BSS_vs_Clim": round(bss_clim, 4),
            "Persistence_BS (Same Pairs)": round(bs_pers, 4) if not np.isnan(bs_pers) else None,
            "BSS_vs_Persistence": round(bss_pers, 4) if not np.isnan(bss_pers) else None,
        })

    return {
        "lead_summary_df": pd.DataFrame(summary_rows),
        "paired_df": merged.sort_values(["Valid_UTC", "Run_Cycle_UTC"], ascending=[False, False]),
    }


# ==============================================================================
# 7. CHART STYLING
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
# 8. SIDEBAR CONTROLS & IN-MEMORY EXECUTION
# ==============================================================================
with st.sidebar:
    st.header("🛰️ Live Station & Ensemble Settings")
    station_id = st.text_input("WMO Station ID", value=DEFAULT_STATION).strip()
    days_back = st.slider("Ogimet Live Lookback (Days)", 2, 14, 10)
    forecast_days = st.slider("ECMWF Forecast Horizon (Days)", 1, 10, 10)
    winter_only = st.checkbox("Enforce Nov 15 – Feb 29 Winter Filter", value=True)

    st.markdown("---")
    st.header("🔬 Gultepe Eq. 27 Microphysics")
    nd_cm3 = st.slider(
        "Fog Droplet Number Conc. Nd (cm⁻³)",
        min_value=100,
        max_value=400,
        value=350,
        step=25,
        help="Polluted Indo-Gangetic continental fog regime: 300–400 cm⁻³; clean rural: 100–200 cm⁻³.",
    )

    st.markdown("---")
    uploaded_json = st.file_uploader("Override Model JSON (optional)", type=["json"])
    (ML_ARTIFACT, THRESHOLD), json_name = load_repo_ml_artifact(uploaded_json)

    if ML_ARTIFACT is not None:
        st.success(f"✅ Model Loaded: `{json_name}` (Cutoff ≥ {THRESHOLD:.2f})")
    else:
        st.error("❌ `amritsar_fog_forecast_results.json` not found in GitHub repo root.")

    refresh_btn = st.button("🔄 Refresh Live Forecast", type="primary", use_container_width=True)

st.title("🌫️ Amritsar (WMO 42071) Hybrid LWC–Gultepe & ML Fog Forecast")
st.caption(
    "Visibility Physics: **Gultepe et al. (2006) Eq. 27** (`VIS = 1.002 / (LWC·Nd)^0.6473` when `T−Td ≤ 0.5°C, RH ≥ 96%`) "
    "+ **Gultepe & Milbrandt (2009) 5% Percentile RH Fallback** (`VIS = −0.000114·RH^2.7 + 27.45`)"
)

if ML_ARTIFACT is None:
    st.stop()

if refresh_btn:
    st.cache_data.clear()

now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

with st.spinner("Fetching live Ogimet observations & computing Hybrid LWC–Gultepe visibility + 51-member ML probabilities..."):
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
            nd_cm3=float(nd_cm3),
        )
    except Exception as err:
        st.error(f"Forecast pipeline error: {err}")
        st.stop()

try:
    log_status = sync_forecast_log(forecast_out, obs_grid, now_utc)
except Exception as log_err:
    log_status = f"Logging skipped ({type(log_err).__name__}: {log_err})"

# ==============================================================================
# 9. FORECAST OUTPUTS (VISIBILITY + ML ALERTS, CHARTS & TABLES)
# ==============================================================================
if not obs_grid.empty:
    real_obs_only = obs_grid[obs_grid["Is_Interpolated"] == 0]
    latest_obs = real_obs_only.iloc[-1] if not real_obs_only.empty else obs_grid.iloc[-1]
    dry_haze_count = int(clean_obs["Dry_Haze_Flag"].sum()) if "Dry_Haze_Flag" in clean_obs.columns else 0
    st.info(
        f"📡 **Latest Real Ogimet Obs ({latest_obs['Datetime_UTC']:%Y-%m-%d %H:%M UTC}):** "
        f"`T={latest_obs['T']:.1f}°C` | `Td={latest_obs['Td']:.1f}°C` | `RH={latest_obs['Hr']:.0f}%` | "
        f"`Wind={latest_obs['ff']:.2f} m/s` | `Vis={latest_obs['Vis']:.0f} m`  |  "
        f"**Gultepe Eq. 27 `Nd`:** `{nd_cm3} cm⁻³` | Substituted Vis steps/member: `{diag['avg_vis_substituted_per_member']}` | Dry-haze excluded: `{dry_haze_count}`"
    )
else:
    st.warning("⚠️ No active winter-window Ogimet rows found for this date; running pure 51-member ECMWF ensemble.")

# 1. Highest-severity ML probability slot
forecast_out["_tier_rank"] = forecast_out["Risk_Tier"].map(TIER_SEVERITY).fillna(0)
max_tier_rank = int(forecast_out["_tier_rank"].max())
top_tier_slots = forecast_out[forecast_out["_tier_rank"] == max_tier_rank]
alert_idx = int(top_tier_slots["Fog_Prob_Mean"].idxmax())
alert_row = forecast_out.loc[alert_idx]

alert_tier = str(alert_row["Risk_Tier"])
alert_prob = float(alert_row["Fog_Prob_Mean"])
alert_agree = float(alert_row["Members_Alert_Pct"])
alert_time_ist = alert_row["Valid_IST"].strftime("%b %d %H:%M IST")
total_ml_fog_hrs = int(forecast_out["Fog_Alert"].sum() * 3)

# 2. Minimum Hybrid Gultepe Visibility slot + Physical Fog Conditions Alert
min_vis_idx = int(forecast_out["Vis_Mean_m"].idxmin())
min_vis_row = forecast_out.loc[min_vis_idx]
min_vis_m = float(min_vis_row["Vis_Mean_m"])
min_vis_lwc = float(min_vis_row["LWC_Mean_gm3"])
min_vis_time_ist = min_vis_row["Weather_IST"].strftime("%b %d %H:%M IST")
min_vis_cat = str(min_vis_row["Vis_Fog_Category"])
total_vis_fog_hrs = int(forecast_out["Vis_Fog_Alert"].sum() * 3)

# Combined Alert Banner driven by both Hybrid Visibility Physics and ML Probability
if min_vis_m < 200.0 and int(min_vis_row["Vis_Fog_Alert"]) == 1:
    st.error(
        f"🔴 **DENSE FOG VISIBILITY & ML ALERT:** Calculated Hybrid Gultepe visibility drops to **{min_vis_m:.0f} m** "
        f"(`{min_vis_cat}`, diagnosed `LWC = {min_vis_lwc:.3f} g/m³`) at **{min_vis_time_ist}** "
        f"({total_vis_fog_hrs} hrs with `Vis ≤ 1000 m` & physical fog conditions). "
        f"ML 51-member peak: **{alert_prob*100:.1f}%** (**{alert_agree:.0f}%** agreement) at **{alert_time_ist}**."
    )
elif int(min_vis_row["Vis_Fog_Alert"]) == 1 or alert_tier in ("HIGH FOG RISK", "MODERATE FOG (ALERT)"):
    st.warning(
        f"🟡 **FOG ADVISORY (VISIBILITY + ML):** Minimum calculated visibility **{min_vis_m:.0f} m** "
        f"(`{min_vis_cat}`) at **{min_vis_time_ist}** ({total_vis_fog_hrs} physical fog hrs). "
        f"ML 51-member peak: **{alert_prob*100:.1f}%** (**{alert_agree:.0f}%** agreement) at **{alert_time_ist}**."
    )
elif alert_tier == "FOG WATCH":
    st.info(
        f"🔵 **FOG WATCH:** Minimum calculated visibility **{min_vis_m:.0f} m** at **{min_vis_time_ist}**; "
        f"ML 51-member probability reaches **{alert_prob*100:.1f}%** at **{alert_time_ist}**."
    )
else:
    st.success(
        f"🟢 **CLEAR / LOW FOG RISK:** Minimum calculated visibility stays at **{min_vis_m:.0f} m** "
        f"and ML probability peaks at **{alert_prob*100:.1f}%**."
    )

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Min Hybrid Gultepe Visibility",
    f"{min_vis_m:.0f} m",
    f"{min_vis_cat} at {min_vis_time_ist}",
)
k2.metric(
    "Vis + Physical Fog Alert Hours",
    f"{total_vis_fog_hrs} hrs",
    f"Vis ≤ 1000m, T−Td ≤ 2°C, RH ≥ 90%, ff ≤ 2.5 m/s",
)
k3.metric(
    "Highest-Risk ML Slot Prob",
    f"{alert_prob*100:.1f}%",
    f"{alert_agree:.0f}% members at {alert_time_ist}",
)
k4.metric(
    f"ML Fog Alert Hours ({forecast_days}d)",
    f"{total_ml_fog_hrs} hrs",
    f"Slots ≥ {THRESHOLD:.2f}",
)

tab_charts, tab_tables, tab_verif = st.tabs([
    "📈 Hybrid Visibility & ML Ensemble Charts",
    "📋 Daily & 3-Hourly Forecast Tables",
    "🎯 Auto-Log & Stratified Brier Skill Score",
])

with tab_charts:
    st.markdown("#### Calculated Hybrid Gultepe Visibility (`Vis_Mean_m` & `P10–P90`) + Physical Fog Alerts (`Weather_IST`)")
    fig_v, ax_v = plt.subplots(figsize=(12, 4.0))
    fig_v.patch.set_alpha(0)
    style_ax(ax_v)

    ax_v.fill_between(
        forecast_out["Weather_IST"],
        forecast_out["Vis_P10_m"],
        forecast_out["Vis_P90_m"],
        color="#38bdf8",
        alpha=0.20,
        label="51-Member Visibility P10–P90 (m)",
    )
    ax_v.plot(
        forecast_out["Weather_IST"],
        forecast_out["Vis_Mean_m"],
        color="#38bdf8",
        linewidth=2.3,
        label="Ensemble Mean Hybrid Visibility (m)",
    )

    vis_alert_pts = forecast_out[forecast_out["Vis_Fog_Alert"] == 1]
    if not vis_alert_pts.empty:
        ax_v.scatter(
            vis_alert_pts["Weather_IST"],
            vis_alert_pts["Vis_Mean_m"],
            color="#ef4444",
            s=42,
            zorder=5,
            label="Vis + Physical Fog Alert = 1",
        )

    ax_v.axhspan(0, 200, color="#991b1b", alpha=0.16, label="Dense Fog (<200 m)")
    ax_v.axhspan(200, 1000, color="#ef4444", alpha=0.08, label="Moderate/Shallow Fog (200–1000 m)")
    ax_v.axhline(1000, color="#ef4444", linestyle="--", linewidth=1.2)
    ax_v.axhline(200, color="#f97316", linestyle=":", linewidth=1.2)
    ax_v.set_ylabel("Visibility (m)", weight="bold")
    ax_v.set_ylim(0, 10500)
    ax_v.legend(loc="upper right", framealpha=0.15, labelcolor="white")
    plt.tight_layout()
    st.pyplot(fig_v, clear_figure=True)

    st.markdown("#### 51-Member ECMWF Ensemble ML Fog Probability & Consensus (`Valid_IST`)")
    fig, ax = plt.subplots(figsize=(12, 4.0))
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
    h72_rows = forecast_out[forecast_out["Lead_Hours"] >= 72.0]
    if not h72_rows.empty:
        ax.axvline(
            h72_rows.iloc[0]["Valid_IST"],
            color="#94a3b8",
            linestyle="-.",
            alpha=0.8,
            label="+72h Extended Horizon",
        )
    ax.set_ylabel("Probability / Agreement (%)", weight="bold")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", framealpha=0.15, labelcolor="white")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🌡️ Input Temperature & Dew Point (`Weather_IST`)")
        fig_t, ax_t = plt.subplots(figsize=(6.5, 3.4))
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
        fig_w, ax_w = plt.subplots(figsize=(6.5, 3.4))
        fig_w.patch.set_alpha(0)
        style_ax(ax_w)
        ax_w.plot(forecast_out["Weather_IST"], forecast_out["Hr"], color="#10b981", linewidth=2, label="RH (%)")
        ax_w.axhline(96, color="#10b981", linestyle=":", alpha=0.8, label="LWC Condensation RH (96%)")
        ax_w2 = ax_w.twinx()
        ax_w2.plot(forecast_out["Weather_IST"], forecast_out["ff"], color="#eab308", linewidth=1.8, linestyle="--", label="Wind (m/s)")
        ax_w2.tick_params(colors="#eab308", labelsize=9)
        ax_w2.set_ylabel("Wind (m/s)", color="#eab308", weight="bold")
        ax_w.set_ylabel("RH (%)", color="#10b981", weight="bold")
        ax_w.set_ylim(0, 105)
        plt.tight_layout()
        st.pyplot(fig_w, clear_figure=True)

with tab_tables:
    st.markdown("#### 📅 Daily Fog Forecast Summary (IST — Hybrid Visibility & ML Ensemble)")
    forecast_out["Date_IST"] = forecast_out["Valid_IST"].dt.date
    forecast_out["Hour_IST"] = forecast_out["Valid_IST"].dt.hour

    daily_rows = []
    for date_val, grp in forecast_out.groupby("Date_IST", sort=True):
        morn_mask = grp["Hour_IST"].between(4, 10)
        morn_members = members_out.loc[grp.index[morn_mask]]
        if not morn_members.empty:
            morning_agree_pct = float(((morn_members >= THRESHOLD).any(axis=0)).mean() * 100.0)
        else:
            morning_agree_pct = np.nan

        day_max_rank = int(grp["_tier_rank"].max())
        day_top_slots = grp[grp["_tier_rank"] == day_max_rank]
        day_peak_idx = int(day_top_slots["Fog_Prob_Mean"].idxmax())
        day_peak_row = grp.loc[day_peak_idx]

        p_max = float(day_peak_row["Fog_Prob_Mean"])
        a_max = float(day_peak_row["Members_Alert_Pct"])

        worst_vis_cat = max(grp["Vis_Fog_Category"], key=lambda x: VIS_SEVERITY_RANK.get(x, 0))

        daily_rows.append({
            "Date_IST": date_val,
            "Min_Hybrid_Vis_m": int(grp["Vis_Mean_m"].min()),
            "Worst_Vis_Category": worst_vis_cat,
            "Vis_Fog_Alert_Hours": int(grp["Vis_Fog_Alert"].sum() * 3),
            "Morning_ML_Agree_Pct (04–10 IST)": round(morning_agree_pct, 1) if not np.isnan(morning_agree_pct) else None,
            "Peak_ML_Slot_Prob": round(p_max, 4),
            "Peak_ML_Agree_Pct": round(a_max, 1),
            "ML_Fog_Alert_Hours": int(grp["Fog_Alert"].sum() * 3),
            "Min_Temp_C": round(float(grp["T"].min()), 2),
            "Min_Spread_C": round(float(grp["T-Td"].min()), 2),
            "Daily_ML_Outlook": str(day_peak_row["Risk_Tier"]),
        })
    daily_summary = pd.DataFrame(daily_rows)
    st.dataframe(daily_summary, use_container_width=True, hide_index=True)

    st.markdown("#### 🕒 3-Hourly Synoptic Forecast Output (Calculated Visibility, Physical Alerts & ML Probabilities)")
    display_cols = [
        "Weather_IST", "Valid_IST", "Lead_Hours", "Source",
        "Vis_P10_m", "Vis_Mean_m", "Vis_P90_m", "LWC_Mean_gm3",
        "Vis_Fog_Alert", "Vis_Fog_Category",
        "Fog_Prob_Mean", "Members_Alert_Pct", "Fog_Alert", "Risk_Tier",
        "T", "Td", "T-Td", "Hr", "ff", "P",
    ]
    st.dataframe(forecast_out[display_cols], use_container_width=True, hide_index=True)

with tab_verif:
    st.markdown("#### 🎯 Automatic Forecast Logging & Lead-Time Stratified Brier Skill Score (BSS)")
    st.caption(
        f"Log Status: **{log_status}**  |  "
        "Scores verified runs by lead horizon (`0–6 h`, `6–24 h`, `24–72 h`, `>72 h`) against "
        "**Month × UTC-Hour Climatology** and **Same-Pair Persistence**."
    )

    verif_stats = compute_stratified_brier_verification(obs_grid)
    if verif_stats and not verif_stats["lead_summary_df"].empty:
        st.dataframe(verif_stats["lead_summary_df"], use_container_width=True, hide_index=True)
        with st.expander("View Paired Forecast vs. Observed Records"):
            st.dataframe(verif_stats["paired_df"], use_container_width=True, hide_index=True)
    else:
        st.info(
            "Current forecast cycle has been logged. Once new Ogimet SYNOP reports arrive "
            "for these valid times, lead-stratified Brier Skill Scores will populate automatically."
        )
