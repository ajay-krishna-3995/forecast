import re
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st
from lxml import html

# ----------------------------------------------------------------- Config
st.set_page_config(page_title="Ogimet SYNOP Raw Downloader", layout="wide")

URL = "https://www.ogimet.com/cgi-bin/gsynres"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

SHEET_HOURS = [0, 3, 6, 9, 12, 15, 18, 21]
TMIN_HOUR = 3

FIELDS = ["T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ddd", "ff", "P", "Prec", "Vis", "Nt", "Nh"]
DEFAULT_COLS = [
    "T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ddd", "ff", "P",
    "Prec", "Nt", "Nh", "Vis", "WW", "W1", "W2"
]

DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
TIME_RE = re.compile(r"^(\d{2}):(\d{2})$")
BOTH_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})\s+(\d{2}):(\d{2})$")
PLACEHOLDER_RE = re.compile(r"^-+$")


# ---------------------------------------------------------------- Parsing
def canon(text):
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
            if any(re.sub(r"\s+", "", c.text_content()).startswith("Tmin")
                   for c in cells):
                return rows, cells
    return None, None


def clean(s):
    s = s.strip()
    return "" if PLACEHOLDER_RE.match(s) else s


def num(s):
    s = clean(s)
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def vis_m(s):
    v = num(s)
    return None if v is None else int(round(v * 1000))


def parse_page(tree):
    rows, head = find_table(tree)
    if rows is None:
        return None
    cols = [canon(c.text_content()) for c in head]
    cols = cols[cols.index("T"):] if "T" in cols else DEFAULT_COLS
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
        for name in FIELDS:
            j = idx.get(name)
            rec[name] = clean(vals[j]) if j is not None and j < len(vals) else ""
        records.append(rec)
    return records


# --------------------------------------------------------------- Download
def fetch_latest_days(station, end_utc, ndays=3, attempts=5):
    """Fetch `ndays` ending at `end_utc` from Ogimet."""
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
    for i in range(attempts):
        try:
            r = requests.get(URL, params=params, headers=HEADERS, timeout=90)
            if r.status_code == 200:
                records = parse_page(html.fromstring(r.content))
                if records is not None:
                    return records
        except requests.RequestException:
            pass
        time.sleep(3 * (i + 1))
    return []


def build_raw_dataframe(reports, start_utc, end_utc):
    rows = []
    for rec in sorted(reports, key=lambda x: x["dt"], reverse=True):
        dt = rec["dt"]
        if start_utc <= dt <= end_utc:
            row = {
                "Date_UTC": dt.strftime("%Y-%m-%d"),
                "Time_UTC": dt.strftime("%H:%M"),
                "Hour_UTC": dt.hour,
            }
            for k in FIELDS:
                if k in ("ddd", "Prec", "WW", "W1", "W2"):
                    row[k] = rec[k]
                else:
                    val = num(rec[k])
                    row[k] = val if val is not None else rec[k]
            rows.append(row)
    return pd.DataFrame(rows)


def build_sheet_dataframe(reports, start_utc, end_utc):
    """Build the Sheet Summary Table matching the second script's format."""
    filtered = {
        rec["dt"]: rec
        for rec in reports
        if start_utc <= rec["dt"] <= end_utc
    }
    if not filtered:
        return pd.DataFrame()

    sheet_rows = []
    day = start_utc.date()
    end_day = end_utc.date()

    while day <= end_day:
        day_reports = [r for dt, r in filtered.items() if dt.date() == day]

        def rep(hour):
            return filtered.get(datetime(day.year, day.month, day.day, hour, 0, tzinfo=timezone.utc))

        vis_vals = [v for v in (num(r["Vis"]) for r in day_reports) if v is not None]
        fog_lean = int(round(min(vis_vals) * 1000)) if vis_vals else None

        r03 = rep(TMIN_HOUR)
        tmin_val = num(r03["Tmin"]) if r03 else None
        if tmin_val is None:
            t_vals = [v for v in (num(r["T"]) for r in day_reports) if v is not None]
            tmin_val = min(t_vals) if t_vals else None

        row = {
            "Date": day,
            "Fog_Lean_MinVis_m": fog_lean,
        }
        for h in SHEET_HOURS:
            r = rep(h)
            row[f"Fog_{h}UTC_m"] = vis_m(r["Vis"]) if r else None

        row["Temp_Lean_Tmin"] = tmin_val
        for h in SHEET_HOURS:
            r = rep(h)
            row[f"Temp_{h}UTC"] = num(r["T"]) if r else None

        sheet_rows.append(row)
        day += timedelta(days=1)

    return pd.DataFrame(sheet_rows)


# --------------------------------------------------------------- UI Layout
st.title("🛰️ Ogimet Latest Raw SYNOP Data")

now_utc = datetime.now(timezone.utc)
default_start_utc = now_utc - timedelta(days=2)

st.caption(
    f"Current UTC Time: **{now_utc.strftime('%Y-%m-%d %H:%M UTC')}** | "
    f"Fetching last 2 days (**{default_start_utc.strftime('%Y-%m-%d %H:%M UTC')}** to **{now_utc.strftime('%Y-%m-%d %H:%M UTC')}**)"
)

with st.sidebar:
    st.header("Query Settings")
    station_id = st.text_input(
        "WMO Station / City Code",
        value="42182",
        help="5-digit WMO station code (e.g., 42182 for New Delhi/Safdarjung, 42492 for Patna)."
    ).strip()

    days_back = st.number_input(
        "Days Back from Current UTC",
        min_value=1,
        max_value=10,
        value=2
    )

    fetch_btn = st.button("Fetch Latest Data", type="primary", use_container_width=True)

# Auto-fetch on first load or when button is clicked
if fetch_btn or "raw_df" not in st.session_state:
    if not station_id:
        st.error("Please enter a valid WMO Station ID.")
    else:
        current_utc = datetime.now(timezone.utc)
        start_utc = current_utc - timedelta(days=int(days_back))
        with st.spinner(f"Downloading latest SYNOP reports for station {station_id}..."):
            # Request days_back + 1 to ensure full boundary coverage across UTC midnight
            raw_records = fetch_latest_days(station_id, current_utc, ndays=int(days_back) + 1)
            df_raw = build_raw_dataframe(raw_records, start_utc, current_utc)
            df_sheet = build_sheet_dataframe(raw_records, start_utc, current_utc)
            st.session_state["raw_df"] = df_raw
            st.session_state["sheet_df"] = df_sheet
            st.session_state["meta"] = (station_id, start_utc, current_utc)

if "raw_df" in st.session_state:
    df_raw = st.session_state["raw_df"]
    df_sheet = st.session_state["sheet_df"]
    st_id, s_utc, e_utc = st.session_state["meta"]

    if df_raw.empty:
        st.warning(f"No decoded SYNOP reports found for station **{st_id}** in the last {days_back} day(s).")
    else:
        tab_raw, tab_sheet = st.tabs(["📄 Raw Decoded Reports", "📊 Sheet Summary Table"])
        tag = f"{s_utc:%Y%m%d_%H%M}_to_{e_utc:%Y%m%d_%H%M}_UTC"

        with tab_raw:
            available_hours = sorted(df_raw["Hour_UTC"].unique())
            latest_hour = int(df_raw.iloc[0]["Hour_UTC"])
            default_hour_selection = [e_utc.hour] if e_utc.hour in available_hours else [latest_hour]

            col_filter, col_all = st.columns([3, 1])
            with col_filter:
                selected_hours = st.multiselect(
                    "Select UTC Hour(s)",
                    options=available_hours,
                    default=default_hour_selection,
                    format_func=lambda h: f"{h:02d}:00 UTC"
                )
            with col_all:
                st.write("")
                st.write("")
                show_all = st.checkbox("Show All UTC Hours", value=False)

            if show_all or not selected_hours:
                filtered_df = df_raw.copy()
            else:
                filtered_df = df_raw[df_raw["Hour_UTC"].isin(selected_hours)].copy()

            display_df = filtered_df.drop(columns=["Hour_UTC"])

            st.subheader(f"Station {st_id} — Raw Decoded SYNOP Reports ({len(display_df)} rows)")
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            st.download_button(
                label="⬇️ Download Raw CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{st_id}_raw_{tag}.csv",
                mime="text/csv"
            )

        with tab_sheet:
            st.subheader("Sheet Layout Data")
            export_sheet = df_sheet.copy()
            export_sheet["Date"] = pd.to_datetime(export_sheet["Date"]).dt.strftime("%Y%m%d")
            st.dataframe(export_sheet, use_container_width=True, hide_index=True)

            st.download_button(
                label="⬇️ Download Sheet CSV",
                data=export_sheet.to_csv(index=False).encode("utf-8"),
                file_name=f"{st_id}_sheet_{tag}.csv",
                mime="text/csv"
            )