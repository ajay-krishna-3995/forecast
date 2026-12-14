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
from lxml import html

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

DEFAULT_STATION = "42071"
LAT = 31.6340
LON = 74.8723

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

WIND_DIR_MAP = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}


# ==============================================================================
# 2. IN-MEMORY OGIMET SYNOP FETCHER (LAST 10 DAYS)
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
    """Fetches last `ndays` of Ogimet SYNOP reports directly into a DataFrame in memory."""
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

    records = []
    for i in range(attempts):
        try:
            r = requests.get(OGIMET_URL, params=params, headers=OGIMET_HEADERS, timeout=90)
            if r.status_code == 200:
                parsed = parse_ogimet_page(html.fromstring(r.content))
                if parsed is not None:
                    records = parsed
                    break
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))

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
    return pd.DataFrame(rows)


# ==============================================================================
# 3. IN-MEMORY DOMAIN CLEANING & QC PIPELINE
# ==============================================================================
def clean_ogimet_in_memory(ds_raw: pd.DataFrame, apply_winter_filter: bool = True) -> pd.DataFrame:
    """Cleans raw Ogimet DataFrame in memory without writing any files to disk."""
    if ds_raw is None or ds_raw.empty:
        return pd.DataFrame()

    ds = ds_raw.copy()
    ds["Datetime_UTC"] = pd.to_datetime(
        ds["Date_UTC"].astype(str) + " " + ds["Time_UTC"].astype(str),
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    ds = ds.dropna(subset=["Datetime_UTC"]).copy()

    if apply_winter_filter:
        m = ds["Datetime_UTC"].dt.month
        d = ds["Datetime_UTC"].dt.day
        winter_mask = ((m == 11) & (d >= 15)) | (m == 12) | (m == 1) | ((m == 2) & (d <= 28))
        daily_ds = ds[winter_mask].copy()
    else:
        daily_ds = ds.copy()

    if daily_ds.empty:
        return pd.DataFrame()

    daily_ds["Prec_mm"] = (
        daily_ds["Prec"]
        .astype(str)
        .str.split("/")
        .str[0]
        .pipe(pd.to_numeric, errors="coerce")
    )

    numeric_cols = ["T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ff", "P", "Vis"]
    for col in numeric_cols:
        if col in daily_ds.columns:
            daily_ds[col] = pd.to_numeric(daily_ds[col], errors="coerce")

    daily_ds = daily_ds.sort_values("Datetime_UTC").reset_index(drop=True)
    daily_ds["ddd_clean"] = daily_ds["ddd"].astype(str).str.strip().str.upper()
    daily_ds["ddd_clean"] = daily_ds["ddd_clean"].where(
        daily_ds["ddd_clean"].isin(WIND_DIR_MAP.keys()), np.nan
    )
    daily_ds["ddd_clean"] = daily_ds["ddd_clean"].ffill().bfill()
    daily_ds["Wind_Deg"] = daily_ds["ddd_clean"].map(WIND_DIR_MAP).fillna(270.0)

    # Physical outlier bounds
    daily_ds["Hr"] = daily_ds["Hr"].where(daily_ds["Hr"] <= 100, np.nan)
    daily_ds["Hr"] = daily_ds["Hr"].where(daily_ds["Hr"] >= 40, np.nan)
    daily_ds["ff"] = daily_ds["ff"].where(daily_ds["ff"] <= 20, np.nan)
    daily_ds["P"] = daily_ds["P"].where(daily_ds["P"] <= 1035, np.nan)
    daily_ds["P"] = daily_ds["P"].where(daily_ds["P"] >= 980, np.nan)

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

    daily_ds["Vis"] = pd.to_numeric(daily_ds["Vis"], errors="coerce")
    daily_ds["Fog_Label"] = np.select(
        [daily_ds["Vis"] <= 1000.0, daily_ds["Vis"] > 1000.0],
        ["1", "0"],
        default="Missing Vis",
    )
    daily_ds["Fog_Label"] = daily_ds["Fog_Label"].replace("Missing Vis", np.nan)

    daily_ds["T"] = daily_ds["T"].where(daily_ds["T"] >= 5, np.nan)
    daily_ds["T"] = daily_ds["T"].where(daily_ds["T"] <= 40, np.nan)
    daily_ds[["T", "Td"]] = daily_ds[["T", "Td"]].interpolate(
        method="linear", limit_direction="both"
    )

    daily_ds["T-Td"] = (daily_ds["T"] - daily_ds["Td"]).where(
        (daily_ds["T"] - daily_ds["Td"]) >= 0, 0.0
    )

    daily_ds = daily_ds.dropna(subset=["Fog_Label"]).copy()
    daily_ds["Fog_Label"] = daily_ds["Fog_Label"].astype(int)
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


def get_member_cols(df: pd.DataFrame, variable: str) -> list:
    return sorted(
        col for col in df.columns
        if col == variable or col.startswith(f"{variable}_member")
    )


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ecmwf_ensemble_51(lat: float = LAT, lon: float = LON, forecast_days: int = 10) -> pd.DataFrame:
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
    return hourly[hourly["Datetime_UTC"].dt.hour % 3 == 0].copy().reset_index(drop=True)


def prepare_3h_obs_grid(clean_obs_df: pd.DataFrame) -> pd.DataFrame:
    obs = clean_obs_df.drop(columns=["Tmax", "Tmin"], errors="ignore").copy()
    obs["Datetime_UTC"] = pd.to_datetime(obs["Datetime_UTC"])
    obs = (
        obs.sort_values("Datetime_UTC")
        .drop_duplicates(subset=["Datetime_UTC"], keep="last")
        .reset_index(drop=True)
    )
    grid = pd.date_range(obs["Datetime_UTC"].min(), obs["Datetime_UTC"].max(), freq="3h")
    obs = (
        obs.set_index("Datetime_UTC")
        .reindex(grid)
        .rename_axis("Datetime_UTC")
        .reset_index()
    )
    interp_cols = ["T", "Td", "Hr", "Ta", "ff", "P", "Vis", "Wind_Deg"]
    for col in interp_cols:
        obs[col] = pd.to_numeric(obs[col], errors="coerce")
    obs[interp_cols] = obs[interp_cols].interpolate(method="linear", limit_direction="both")
    obs["Prec_mm"] = pd.to_numeric(obs["Prec_mm"], errors="coerce").fillna(0.0)
    obs["T-Td"] = (obs["T"] - obs["Td"]).clip(lower=0.0)
    obs["Fog_Label"] = (obs["Vis"] <= 1000.0).astype(int)
    obs["Is_Observed"] = 1
    return obs


def build_hybrid_member_features(obs_df: pd.DataFrame, member_fcst_df: pd.DataFrame) -> pd.DataFrame:
    if obs_df is not None and not obs_df.empty:
        t_obs_max = obs_df["Datetime_UTC"].max()
        future_fcst = member_fcst_df[member_fcst_df["Datetime_UTC"] > t_obs_max].copy()
        future_fcst["Is_Observed"] = 0
        obs_core = obs_df[
            ["Datetime_UTC", "T", "Td", "Hr", "Ta", "ff", "P", "Vis", "Prec_mm", "Wind_Deg", "Is_Observed"]
        ].copy()
        g = (
            pd.concat([obs_core, future_fcst], ignore_index=True)
            .sort_values("Datetime_UTC")
            .reset_index(drop=True)
        )
    else:
        g = member_fcst_df.copy().sort_values("Datetime_UTC").reset_index(drop=True)
        g["Is_Observed"] = 0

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

    if g["Vis"].isna().any():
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

    return g


def classify_fog_tier(prob: float, threshold: float) -> str:
    if prob >= 0.70:
        return "HIGH FOG RISK"
    elif prob >= threshold:
        return "MODERATE FOG (ALERT)"
    elif prob >= 0.25:
        return "FOG WATCH"
    return "CLEAR / LOW RISK"


def run_forecast_pipeline(
    clean_obs_df: pd.DataFrame,
    artifact: dict,
    threshold: float,
    lat: float,
    lon: float,
    forecast_days: int,
):
    obs_3h = (
        prepare_3h_obs_grid(clean_obs_df)
        if (clean_obs_df is not None and not clean_obs_df.empty)
        else pd.DataFrame()
    )
    has_obs = not obs_3h.empty
    latest_obs_utc = obs_3h["Datetime_UTC"].max() if has_obs else None

    raw_ens = fetch_ecmwf_ensemble_51(lat=lat, lon=lon, forecast_days=forecast_days)

    t_cols = get_member_cols(raw_ens, "temperature_2m")
    td_cols = get_member_cols(raw_ens, "dew_point_2m")
    rh_cols = get_member_cols(raw_ens, "relative_humidity_2m")
    ta_cols = get_member_cols(raw_ens, "apparent_temperature")
    ff_cols = get_member_cols(raw_ens, "wind_speed_10m")
    wd_cols = get_member_cols(raw_ens, "wind_direction_10m")
    p_cols = get_member_cols(raw_ens, "pressure_msl")
    pr_cols = get_member_cols(raw_ens, "precipitation")
    vis_cols = get_member_cols(raw_ens, "visibility")

    n_members = len(t_cols)
    member_probs = {}
    hybrid_timeline = None

    for i in range(n_members):
        m_raw_df = pd.DataFrame({
            "Datetime_UTC": raw_ens["Datetime_UTC"],
            "T": raw_ens[t_cols[i]],
            "Td": raw_ens[td_cols[i]],
            "Hr": raw_ens[rh_cols[i]],
            "Ta": raw_ens[ta_cols[i]] if ta_cols else np.nan,
            "ff": raw_ens[ff_cols[i]],
            "Wind_Deg": raw_ens[wd_cols[i]] if wd_cols else 270.0,
            "P": raw_ens[p_cols[i]] if p_cols else 1017.0,
            "Prec_mm": raw_ens[pr_cols[i]],
            "Vis": raw_ens[vis_cols[i]] if vis_cols else np.nan,
        })

        feat_m = build_hybrid_member_features(obs_3h, m_raw_df)
        if hybrid_timeline is None:
            hybrid_timeline = feat_m[["Datetime_UTC", "Is_Observed"]].copy()

        member_label = t_cols[i].replace("temperature_2m", "Fog_Prob")
        member_probs[member_label] = predict_from_artifact(feat_m, artifact)

    probs_df = pd.DataFrame(member_probs)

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

    forecast_df = pd.DataFrame({
        "Valid_UTC": hybrid_timeline["Datetime_UTC"] + pd.Timedelta(hours=6),
        "Valid_IST": hybrid_timeline["Datetime_UTC"] + pd.Timedelta(hours=11, minutes=30),
        "Source": np.where(
            hybrid_timeline["Is_Observed"] == 1,
            "LIVE_OBS (Ogimet)",
            "ECMWF_51_ENS",
        ),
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

    # Attach individual member columns for chart plotting
    member_cols_df = probs_df.copy()

    if has_obs:
        start_utc = latest_obs_utc + pd.Timedelta(hours=6)
    else:
        start_utc = pd.Timestamp.utcnow().tz_localize(None).floor("3h")

    end_utc = start_utc + pd.Timedelta(days=forecast_days)
    mask = (forecast_df["Valid_UTC"] >= start_utc) & (forecast_df["Valid_UTC"] <= end_utc)

    forecast_out = forecast_df.loc[mask].copy().reset_index(drop=True)
    members_out = member_cols_df.loc[mask].copy().reset_index(drop=True)

    forecast_out["Fog_Alert"] = (forecast_out["Fog_Prob_Mean"] >= threshold).astype(int)
    forecast_out["Risk_Tier"] = forecast_out["Fog_Prob_Mean"].apply(
        lambda p: classify_fog_tier(p, threshold)
    )

    return forecast_out, members_out, obs_3h


# ==============================================================================
# 5. CHART STYLING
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
# 6. SIDEBAR CONTROLS & IN-MEMORY EXECUTION
# ==============================================================================
with st.sidebar:
    st.header("🛰️ Live Station & Ensemble Settings")
    station_id = st.text_input("WMO Station ID", value=DEFAULT_STATION).strip()
    days_back = st.slider("Ogimet Live Lookback (Days)", 2, 14, 10)
    forecast_days = st.slider("ECMWF Forecast Horizon (Days)", 1, 10, 10)
    winter_only = st.checkbox("Enforce Nov 15 – Feb 28 Winter Filter", value=True)

    st.markdown("---")
    uploaded_json = st.file_uploader("Override Model JSON (optional)", type=["json"])
    (ML_ARTIFACT, THRESHOLD), json_name = load_repo_ml_artifact(uploaded_json)

    if ML_ARTIFACT is not None:
        st.success(f"✅ Model Loaded: `{json_name}` (Cutoff ≥ {THRESHOLD:.2f})")
    else:
        st.error("❌ `amritsar_fog_forecast_results.json` not found in GitHub repo root.")

    refresh_btn = st.button("🔄 Refresh Live Forecast", type="primary", use_container_width=True)

st.title("🌫️ Amritsar (WMO 42071) Live Fog Forecast")
st.caption(
    "In-Memory Pipeline: **Ogimet 10-Day Live SYNOP** + **51-Member ECMWF IFS Ensemble** "
    "→ **30-Feature Logistic Regression (`ROC-AUC 0.9186`)**"
)

if ML_ARTIFACT is None:
    st.stop()

if refresh_btn:
    st.cache_data.clear()

now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

with st.spinner("Fetching live Ogimet observations & running 51-member ECMWF ensemble forecast..."):
    raw_ogimet = fetch_ogimet_in_memory(
        station=station_id,
        end_utc_iso=now_utc.isoformat(),
        ndays=int(days_back) + 1,
    )
    clean_obs = clean_ogimet_in_memory(raw_ogimet, apply_winter_filter=winter_only)

    try:
        forecast_out, members_out, obs_grid = run_forecast_pipeline(
            clean_obs_df=clean_obs,
            artifact=ML_ARTIFACT,
            threshold=THRESHOLD,
            lat=LAT,
            lon=LON,
            forecast_days=forecast_days,
        )
    except Exception as err:
        st.error(f"Forecast pipeline error: {err}")
        st.stop()

# ==============================================================================
# 7. FORECAST OUTPUTS ONLY (KPI CARDS, CHARTS & FORECAST TABLES)
# ==============================================================================
if not obs_grid.empty:
    latest_obs = obs_grid.iloc[-1]
    st.info(
        f"📡 **Anchored to Live Ogimet Obs ({latest_obs['Datetime_UTC']:%Y-%m-%d %H:%M UTC}):** "
        f"`T={latest_obs['T']:.1f}°C` | `Td={latest_obs['Td']:.1f}°C` | `RH={latest_obs['Hr']:.0f}%` | "
        f"`Wind={latest_obs['ff']:.2f} m/s` | `Vis={latest_obs['Vis']:.0f} m`"
    )
else:
    st.warning("⚠️ No active winter-window Ogimet rows found for this date; running pure 51-member ECMWF ensemble.")

peak_prob = float(forecast_out["Fog_Prob_Mean"].max())
peak_idx = int(forecast_out["Fog_Prob_Mean"].idxmax())
peak_time_ist = forecast_out.loc[peak_idx, "Valid_IST"].strftime("%b %d %H:%M IST")
peak_agree = float(forecast_out["Members_Alert_Pct"].max())
total_fog_hrs = int(forecast_out["Fog_Alert"].sum() * 3)

nowcast_row = forecast_out.iloc[0]
nowcast_prob = float(nowcast_row["Fog_Prob_Mean"])
nowcast_valid_ist = nowcast_row["Valid_IST"].strftime("%b %d %H:%M IST")

if peak_prob >= 0.70:
    st.error(
        f"🔴 **HIGH FOG RISK ALERT:** Peak 51-member probability reaches **{peak_prob*100:.1f}%** "
        f"around **{peak_time_ist}** (**{peak_agree:.0f}%** member consensus, **{total_fog_hrs} fog alert hours**)."
    )
elif peak_prob >= THRESHOLD:
    st.warning(
        f"🟡 **MODERATE FOG ADVISORY:** Ensemble probability exceeds cutoff (≥{THRESHOLD*100:.0f}%), peaking at "
        f"**{peak_prob*100:.1f}%** around **{peak_time_ist}** (**{total_fog_hrs} fog alert hours**)."
    )
else:
    st.success(
        f"🟢 **CLEAR / LOW FOG RISK:** Peak 51-member probability stays below cutoff at **{peak_prob*100:.1f}%**."
    )

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    f"Next +6h Nowcast ({nowcast_valid_ist})",
    f"{nowcast_prob*100:.1f}%",
    f"Alert = {int(nowcast_row['Fog_Alert'])} ({nowcast_row['Risk_Tier']})",
)
k2.metric("Peak Ensemble Fog Prob", f"{peak_prob*100:.1f}%", f"At {peak_time_ist}")
k3.metric("Max 51-Member Agreement", f"{peak_agree:.0f}%", f"Members ≥ {THRESHOLD:.2f}")
k4.metric(f"Forecast Fog Hours ({forecast_days}d)", f"{total_fog_hrs} hrs", f"Slots ≥ {THRESHOLD:.2f}")

st.markdown("---")
st.markdown("#### 📈 51-Member ECMWF Ensemble ML Fog Probability & Consensus (IST)")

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
    label=f"CV Optimal Threshold ({THRESHOLD*100:.0f}%)",
)
ax.set_ylabel("Probability / Agreement (%)", weight="bold")
ax.set_ylim(0, 105)
ax.legend(loc="upper right", framealpha=0.15, labelcolor="white")
plt.tight_layout()
st.pyplot(fig, clear_figure=True)

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### 🌡️ Temperature & Dew Point Forecast (IST)")
    fig_t, ax_t = plt.subplots(figsize=(6.5, 3.5))
    fig_t.patch.set_alpha(0)
    style_ax(ax_t)
    ax_t.plot(forecast_out["Valid_IST"], forecast_out["T"], color="#f97316", linewidth=2, label="Temp (°C)")
    ax_t.plot(forecast_out["Valid_IST"], forecast_out["Td"], color="#38bdf8", linewidth=1.8, linestyle="--", label="Dew Point (°C)")
    ax_t.set_ylabel("°C", weight="bold")
    ax_t.legend(loc="upper right", framealpha=0.15, labelcolor="white")
    plt.tight_layout()
    st.pyplot(fig_t, clear_figure=True)

with c2:
    st.markdown("#### 💨 Relative Humidity & Wind Speed Forecast (IST)")
    fig_w, ax_w = plt.subplots(figsize=(6.5, 3.5))
    fig_w.patch.set_alpha(0)
    style_ax(ax_w)
    ax_w.plot(forecast_out["Valid_IST"], forecast_out["Hr"], color="#10b981", linewidth=2, label="RH (%)")
    ax_w.axhline(92, color="#10b981", linestyle=":", alpha=0.7, label="High RH (92%)")
    ax_w2 = ax_w.twinx()
    ax_w2.plot(forecast_out["Valid_IST"], forecast_out["ff"], color="#eab308", linewidth=1.8, linestyle="--", label="Wind (m/s)")
    ax_w2.tick_params(colors="#eab308", labelsize=9)
    ax_w2.set_ylabel("Wind (m/s)", color="#eab308", weight="bold")
    ax_w.set_ylabel("RH (%)", color="#10b981", weight="bold")
    ax_w.set_ylim(0, 105)
    plt.tight_layout()
    st.pyplot(fig_w, clear_figure=True)

st.markdown("---")
st.markdown("#### 📅 Daily Fog Forecast Summary (IST)")
forecast_out["Date_IST"] = forecast_out["Valid_IST"].dt.date
daily_summary = forecast_out.groupby("Date_IST", as_index=False).agg(
    Peak_Mean_Prob=("Fog_Prob_Mean", "max"),
    Peak_P90_Prob=("Fog_Prob_P90", "max"),
    Max_Member_Agree_Pct=("Members_Alert_Pct", "max"),
    Fog_Hours=("Fog_Alert", lambda s: int(s.sum() * 3)),
    Min_Temp_C=("T", "min"),
    Min_Spread_C=("T-Td", "min"),
    Mean_Wind_ms=("ff", "mean"),
)
daily_summary["Daily_Outlook"] = daily_summary["Peak_Mean_Prob"].apply(
    lambda p: classify_fog_tier(p, THRESHOLD)
)
st.dataframe(daily_summary, use_container_width=True, hide_index=True)

st.markdown("#### 🕒 3-Hourly Synoptic Fog Forecast Output (IST)")
display_cols = [
    "Valid_IST", "Source", "T", "Td", "T-Td", "Hr", "ff", "P",
    "Fog_Prob_P10", "Fog_Prob_Mean", "Fog_Prob_Median", "Fog_Prob_P90",
    "Members_Alert_Pct", "Fog_Alert", "Risk_Tier",
]
st.dataframe(forecast_out[display_cols], use_container_width=True, hide_index=True)
