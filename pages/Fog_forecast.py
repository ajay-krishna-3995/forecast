import re
import time
from calendar import monthrange
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from lxml import html

# ----------------------------------------------------------------- Config
st.set_page_config(page_title="Ogimet SYNOP Explorer", layout="wide")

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
FIELDS = ["T", "Td", "Hr", "Ta", "Tmax", "Tmin", "ddd", "ff", "P", "Prec", "Vis"]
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


def parse_prec(s):
    """Extract numeric rainfall in mm from strings like '2.4/6h' or '0.0'."""
    s = clean(s)
    if not s:
        return 0.0
    m = re.match(r"^([0-9]*\.?[0-9]+)", s)
    if m:
        return float(m.group(1))
    return 0.0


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
                dt, vals = datetime(y, mo, d, hh, mi), texts[i + 1:]
                break
            m = DATE_RE.match(t)
            if m and i + 1 < len(texts) and TIME_RE.match(texts[i + 1]):
                mo, d, y = map(int, m.groups())
                hh, mi = map(int, TIME_RE.match(texts[i + 1]).groups())
                dt, vals = datetime(y, mo, d, hh, mi), texts[i + 2:]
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
def request_window(station, end_day, ndays, attempts=5):
    params = {
        "ind": station, "lang": "en", "decoded": "yes", "ndays": ndays,
        "ano": end_day.year, "mes": f"{end_day.month:02d}",
        "day": f"{end_day.day:02d}", "hora": "23",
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
        time.sleep(5 * (i + 1))
    return None


def window_options(c0, c1):
    opts = []
    if c1.month == 1:
        feb1 = date(c1.year, 2, 1)
        n = (feb1 - c0).days + 1
        if n <= 32:
            opts.append((feb1, n))
    opts.append((c1, min(32, (c1 - c0).days + 2)))
    return opts


def missing_gaps(reports, c0, c1):
    have = {dt.date() for dt in reports}
    gaps, cur, d = [], None, c0
    while d <= c1:
        if d not in have:
            cur = (cur[0], d) if cur else (d, d)
        elif cur:
            gaps.append(cur)
            cur = None
        d += timedelta(days=1)
    if cur:
        gaps.append(cur)
    return gaps


def fetch_days(station, c0, c1, reports, pause, depth=0):
    gaps = [(c0, c1)]
    for end_day, ndays in window_options(c0, c1):
        records = request_window(station, end_day, ndays)
        time.sleep(pause)
        if records is None:
            continue
        for rec in records:
            reports.setdefault(rec["dt"], rec)
        gaps = missing_gaps(reports, c0, c1)
        if not gaps:
            return []
    if depth == 0 and gaps and gaps != [(c0, c1)]:
        left = []
        for g0, g1 in gaps:
            left += fetch_days(station, g0, g1, reports, pause, depth=1)
        return left
    return gaps


def month_chunks(start, end):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        first = date(y, m, 1)
        last = date(y, m, monthrange(y, m)[1])
        yield max(first, start), min(last, end)
        m += 1
        if m > 12:
            m, y = 1, y + 1


# --------------------------------------------------------- Data Processing
def vis_m(s):
    v = num(s)
    return None if v is None else int(round(v * 1000))


def build_dataframes(start, end, reports):
    # 1. All Reports DataFrame (Unchanged structure)
    rep_rows = []
    for dt in sorted(reports):
        r = reports[dt]
        row = {
            "Date": dt.strftime("%Y-%m-%d"),
            "Time_UTC": dt.strftime("%H:%M"),
            "Datetime": dt,
            "Hour_UTC": dt.hour,
            "Vis_m": vis_m(r["Vis"]),
            "Prec_mm": parse_prec(r["Prec"]),
        }
        for k in FIELDS:
            row[k] = num(r[k]) if k not in ("ddd", "Prec") else r[k]
        rep_rows.append(row)
    df_reports = pd.DataFrame(rep_rows)

    # 2. Sheet Layout DataFrame (Unchanged structure)
    sheet_rows = []
    day = start
    while day <= end:
        day_reports = [r for dt, r in reports.items() if dt.date() == day]

        def rep(hour):
            return reports.get(datetime(day.year, day.month, day.day, hour, 0))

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

    df_sheet = pd.DataFrame(sheet_rows)
    return df_sheet, df_reports


@st.cache_data(show_spinner=False)
def cached_fetch(station, start, end, pause):
    chunks = list(month_chunks(start, end))
    reports = {}
    progress = st.progress(0, text="Starting download from Ogimet...")

    for idx, (c0, c1) in enumerate(chunks):
        progress.progress(
            idx / len(chunks),
            text=f"Downloading {c0.strftime('%Y-%m-%d')} to {c1.strftime('%Y-%m-%d')}..."
        )
        fetch_days(station, c0, c1, reports, pause)

    progress.progress(1.0, text="Download complete!")
    time.sleep(0.5)
    progress.empty()

    lo = datetime(start.year, start.month, start.day)
    hi = datetime(end.year, end.month, end.day) + timedelta(days=1)
    reports = {dt: r for dt, r in reports.items() if lo <= dt < hi}
    gaps = missing_gaps(reports, start, end)
    df_sheet, df_reports = build_dataframes(start, end, reports)
    return df_sheet, df_reports, gaps


def build_single_combined_plot(df_plot, x_col, title_text, is_single_day=True):
    """Build ONE single unified Plotly chart overlaying Visibility, Temp, RH, and Rainfall."""
    fig = go.Figure()

    # 1. Rainfall Bars (yaxis4 - plotted first so bars sit behind lines)
    fig.add_trace(
        go.Bar(
            x=df_plot[x_col],
            y=df_plot["Prec_mm"],
            name="Rainfall (mm)",
            marker_color="rgba(23, 190, 207, 0.35)",
            yaxis="y4",
        )
    )

    # 2. Visibility Line (yaxis1 - Left)
    fig.add_trace(
        go.Scatter(
            x=df_plot[x_col],
            y=df_plot["Vis_m"],
            name="Visibility (m)",
            mode="lines+markers",
            line=dict(color="#1f77b4", width=3),
            marker=dict(size=7),
            connectgaps=True,
            yaxis="y",
        )
    )

    # 3. Temperature Line (yaxis2 - Right 1)
    fig.add_trace(
        go.Scatter(
            x=df_plot[x_col],
            y=df_plot["T"],
            name="Temperature (°C)",
            mode="lines+markers",
            line=dict(color="#d62728", width=2.5),
            marker=dict(size=7),
            connectgaps=True,
            yaxis="y2",
        )
    )

    # 4. Relative Humidity Line (yaxis3 - Right 2)
    fig.add_trace(
        go.Scatter(
            x=df_plot[x_col],
            y=df_plot["Hr"],
            name="Rel. Humidity (%)",
            mode="lines+markers",
            line=dict(color="#2ca02c", width=2, dash="dot"),
            marker=dict(size=6),
            connectgaps=True,
            yaxis="y3",
        )
    )

    max_rain = df_plot["Prec_mm"].max() if not df_plot["Prec_mm"].isna().all() else 0
    rain_upper = max(5.0, float(max_rain) * 1.25)

    fig.update_layout(
        title=title_text,
        height=560,
        hovermode="x unified",
        barmode="overlay",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="left",
            x=0
        ),
        margin=dict(l=70, r=150, t=90, b=50),
        xaxis=dict(
            domain=[0.0, 0.84],
            title="Time (UTC)" if is_single_day else "Date & Time (UTC)",
            type="category" if is_single_day else "date",
        ),
        yaxis=dict(
            title=dict(text="Visibility (m)", font=dict(color="#1f77b4")),
            tickfont=dict(color="#1f77b4"),
            rangemode="tozero",
        ),
        yaxis2=dict(
            title=dict(text="Temp (°C)", font=dict(color="#d62728")),
            tickfont=dict(color="#d62728"),
            overlaying="y",
            side="right",
            position=0.84,
            showgrid=False,
        ),
        yaxis3=dict(
            title=dict(text="RH (%)", font=dict(color="#2ca02c")),
            tickfont=dict(color="#2ca02c"),
            range=[0, 105],
            overlaying="y",
            side="right",
            position=0.92,
            showgrid=False,
        ),
        yaxis4=dict(
            title=dict(text="Rain (mm)", font=dict(color="#17becf")),
            tickfont=dict(color="#17becf"),
            range=[0, rain_upper],
            overlaying="y",
            side="right",
            position=0.99,
            showgrid=False,
        ),
    )

    return fig


# --------------------------------------------------------------- UI Layout
st.title("🌦️ Ogimet Decoded SYNOP Visualizer")
st.markdown("Fetch, visualize, and export daily visibility (fog), temperature, humidity, and rainfall metrics.")

with st.sidebar:
    st.header("Query Parameters")
    station_id = st.text_input(
        "WMO Station / City Code",
        value="42182",
        help="5-digit WMO station code (e.g., 42182 for New Delhi/Safdarjung, 42492 for Patna)."
    ).strip()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=date(2023, 12, 1))
    with col2:
        end_date = st.date_input("End Date", value=date(2024, 1, 15))

    pause_sec = st.slider(
        "Request Pause (seconds)",
        min_value=2,
        max_value=15,
        value=5,
        help="Delay between monthly requests to avoid Ogimet rate limits."
    )

    fetch_btn = st.button("Fetch & Visualize Data", type="primary", use_container_width=True)

if fetch_btn:
    if not station_id:
        st.error("Please enter a valid WMO Station ID.")
    elif start_date > end_date:
        st.error("Start Date must be earlier than or equal to End Date.")
    else:
        df_sheet, df_reports, gaps = cached_fetch(station_id, start_date, end_date, pause_sec)
        st.session_state["data"] = (df_sheet, df_reports, gaps, station_id, start_date, end_date)

if "data" in st.session_state:
    df_sheet, df_reports, gaps, st_id, s_dt, e_dt = st.session_state["data"]

    if df_reports.empty:
        st.warning(f"No SYNOP reports found for station **{st_id}** between **{s_dt}** and **{e_dt}**.")
    else:
        # Summary Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Reports", len(df_reports))
        m2.metric("Days Covered", f"{len(df_sheet) - sum((g1 - g0).days + 1 for g0, g1 in gaps)} / {len(df_sheet)}")
        min_vis = df_sheet["Fog_Lean_MinVis_m"].min()
        m3.metric("Lowest Visibility", f"{int(min_vis)} m" if pd.notna(min_vis) else "N/A")
        min_temp = df_sheet["Temp_Lean_Tmin"].min()
        m4.metric("Lowest Temp (Tmin)", f"{min_temp:.1f} °C" if pd.notna(min_temp) else "N/A")

        if gaps:
            gap_strs = [f"{g0}" if g0 == g1 else f"{g0} to {g1}" for g0, g1 in gaps]
            st.warning(f"⚠️ **Missing Data Gaps:** {', '.join(gap_strs)}")

        # Tabs
        tab_plot, tab_sheet, tab_raw = st.tabs([
            "📈 Unified Weather Plot",
            "📊 Sheet Summary Table",
            "📄 All Raw Reports"
        ])

        with tab_plot:
            view_mode = st.radio(
                "Plot Mode",
                options=["Single Day (00 to 21 UTC)", "Full Date Range (Continuous)"],
                horizontal=True
            )

            # Filter to standard 3-hourly SYNOP slots: 0, 3, 6, 9, 12, 15, 18, 21 UTC
            df_synop_slots = df_reports[df_reports["Hour_UTC"].isin(SHEET_HOURS)].copy()

            if view_mode == "Single Day (00 to 21 UTC)":
                available_days = sorted(df_synop_slots["Date"].unique())
                selected_day = st.select_slider(
                    "Select Date to Inspect Diurnal Cycle",
                    options=available_days,
                    value=available_days[0]
                )

                day_df = df_synop_slots[df_synop_slots["Date"] == selected_day].copy()
                template = pd.DataFrame({
                    "Hour_UTC": SHEET_HOURS,
                    "UTC_Label": [f"{h:02d}:00 UTC" for h in SHEET_HOURS]
                })
                day_merged = pd.merge(template, day_df, on="Hour_UTC", how="left")
                day_merged["Prec_mm"] = day_merged["Prec_mm"].fillna(0.0)

                fig = build_single_combined_plot(
                    day_merged,
                    x_col="UTC_Label",
                    title_text=f"Station {st_id} — Unified Diurnal Profile ({selected_day})",
                    is_single_day=True
                )
                st.plotly_chart(fig, use_container_width=True)

            else:
                fig = build_single_combined_plot(
                    df_synop_slots,
                    x_col="Datetime",
                    title_text=f"Station {st_id} — Unified 3-Hourly Weather ({s_dt} to {e_dt})",
                    is_single_day=False
                )
                st.plotly_chart(fig, use_container_width=True)

        with tab_sheet:
            st.subheader("Sheet Layout Data")
            export_sheet = df_sheet.copy()
            export_sheet["Date"] = pd.to_datetime(export_sheet["Date"]).dt.strftime("%Y%m%d")
            st.dataframe(export_sheet, use_container_width=True)

            tag = f"{s_dt:%Y%m%d}_{e_dt:%Y%m%d}"
            st.download_button(
                label="⬇️ Download Sheet CSV",
                data=export_sheet.to_csv(index=False).encode("utf-8"),
                file_name=f"{st_id}_sheet_{tag}.csv",
                mime="text/csv"
            )

        with tab_raw:
            st.subheader("All Decoded SYNOP Reports")
            export_reports = df_reports.drop(columns=["Datetime", "Hour_UTC", "Vis_m", "Prec_mm"]).copy()
            export_reports["Date"] = pd.to_datetime(export_reports["Date"]).dt.strftime("%Y%m%d")
            st.dataframe(export_reports, use_container_width=True)

            tag = f"{s_dt:%Y%m%d}_{e_dt:%Y%m%d}"
            st.download_button(
                label="⬇️ Download All Reports CSV",
                data=export_reports.to_csv(index=False).encode("utf-8"),
                file_name=f"{st_id}_reports_{tag}.csv",
                mime="text/csv"
            )
