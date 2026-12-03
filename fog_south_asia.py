"""South-Asia fog formula (morning chance) ported from the project's JavaScript. Fitted on ICON forecasts."""
import numpy as np
import pandas as pd

NO_REPORT = [0.1186, -0.32356, -0.33073, -0.00087, -0.17779, 0.09388, 0.61746, -9.1773]
BEFORE = [
    [0.11541, -0.29658, -0.19685, 0.00035, -0.09007, 0.06782, 1.78292, 0.46883, -10.24681],
    [0.12052, -0.31095, -0.28529, -0.00045, -0.12103, 0.09384, 1.32845, 0.48694, -10.38992],
    [0.12161, -0.31559, -0.28135, -0.00085, -0.13046, 0.08692, 0.96663, 0.51723, -10.1949],
    [0.12038, -0.31564, -0.29571, -0.00043, -0.14631, 0.09249, 0.704, 0.54149, -9.89632],
]
VARS = ["relative_humidity_2m", "temperature_2m", "dew_point_2m", "wind_speed_10m", "precipitation", "cloud_cover"]


def morning_chances(df, usual_rate, fog_before=None, suffix=""):
    """Chance (0-1) of a fog morning for each date. df: hourly local time in "time", wind in km/h.
    fog_before: {"YYYY-MM-DD": bool} airport fog mornings. suffix picks an ensemble member."""
    data = df.set_index("time")[[v + suffix for v in VARS]]
    data.columns = VARS
    fog_before = fog_before or {}
    usual = np.log(np.clip(usual_rate, 0.005, 0.995) / (1 - np.clip(usual_rate, 0.005, 0.995)))
    out = {}
    for date in pd.DatetimeIndex(data.index.normalize().unique()):
        hours = pd.date_range(date - pd.Timedelta(hours=6), date + pd.Timedelta(hours=11), freq="h")
        w = data.reindex(hours)  # position 0 = 18 h the day before, 10 = 04 h
        if w.isna().any().any():
            continue
        eve, mor = w.iloc[0:3], w.iloc[10:16]
        inputs = [
            mor.relative_humidity_2m.max(),
            mor.wind_speed_10m.mean(),
            np.log1p(w.precipitation.iloc[3:13].sum() + mor.precipitation.sum()),
            eve.cloud_cover.mean(),
            eve.temperature_2m.mean() - eve.dew_point_2m.mean(),
            eve.temperature_2m.mean() - mor.temperature_2m.min(),
        ]
        weights = NO_REPORT
        for k in range(4):  # newest known morning of the four before
            day = (date - pd.Timedelta(days=k + 1)).strftime("%Y-%m-%d")
            if day in fog_before:
                weights = BEFORE[k]
                inputs.append(float(fog_before[day]))
                break
        inputs.append(usual)
        z = weights[-1] + float(np.dot(weights[:-1], inputs))
        out[date] = float(1 / (1 + np.exp(-z)))
    return pd.Series(out, dtype=float)
