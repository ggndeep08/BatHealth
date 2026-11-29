import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import joblib
from pathlib import Path

# ============================================================
# CONFIGURATION  (unchanged)
# ============================================================

st.set_page_config(
    page_title="BatHealth | Battery Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "battery_cycles_all.csv"
SOH_MODEL_PATH = BASE_DIR / "models" / "final_soh_model.joblib"
SOH_METADATA_PATH = BASE_DIR / "models" / "final_soh_metadata.joblib"
RUL_MODEL_PATH = BASE_DIR / "models" / "final_rul_model.joblib"


# ============================================================
# DESIGN TOKENS
# ============================================================

ACCENT, ACCENT_DK, ACCENT_SOFT = "#0D9488", "#0F766E", "#F0FDFA"
INK, MUTED, LINE, BG = "#0F172A", "#64748B", "#E2E8F0", "#F8FAFC"
SANS = "Inter, system-ui, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, monospace"

# Health bands (project-defined visualisation bands, not a safety standard)
HEALTHY_MIN = 80
DEGRADED_MIN = 70

BANDS = {
    "healthy":  dict(label="Healthy",     fg="#059669", bg="#ECFDF5", bd="#A7F3D0", zone="#D1FAE5"),
    "degraded": dict(label="Degrading",   fg="#B45309", bg="#FFFBEB", bd="#FDE68A", zone="#FEF3C7"),
    "eol":      dict(label="End of life", fg="#E11D48", bg="#FFF1F2", bd="#FECDD3", zone="#FFE4E6"),
}


def health_band(soh):
    if soh >= HEALTHY_MIN:
        return BANDS["healthy"]
    if soh >= DEGRADED_MIN:
        return BANDS["degraded"]
    return BANDS["eol"]


BAND_NOTE = (
    f"Health bands are project-defined visualisation bands: Healthy ≥{HEALTHY_MIN}%, "
    f"Degrading {DEGRADED_MIN}–{HEALTHY_MIN}%, End of life <{DEGRADED_MIN}%. "
    "They are not official EV battery safety standards."
)

# Plotly: one template for every chart in the app
_ax = dict(tickfont=dict(family=MONO, size=11, color=MUTED), zeroline=False,
           linecolor=LINE, title_font=dict(size=12, color=MUTED))
pio.templates["bathealth"] = go.layout.Template(layout=dict(
    font=dict(family=SANS, color=INK, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[ACCENT, "#2563EB", "#F59E0B", "#64748B", "#E11D48"],
    xaxis=dict(showgrid=False, **_ax),
    yaxis=dict(gridcolor="#EEF2F6", **_ax),
    hoverlabel=dict(font_family=MONO, bgcolor="#FFFFFF", bordercolor=LINE),
    legend=dict(orientation="h", y=1.12, x=0, font=dict(size=12)),
    margin=dict(l=8, r=8, t=28, b=8),
))
pio.templates.default = "bathealth"


def show_chart(fig, **_):
    """Single place every chart is rendered (theme=None keeps our template)."""
    st.plotly_chart(fig, theme=None, use_container_width=True)


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, .stApp, .stApp * {{ font-family: {SANS}; }}
/* Keep Streamlit's icon font (sidebar arrow, expanders, etc.) */
[data-testid="stIconMaterial"], span[class*="material-symbols"], span[class*="material-icons"],
[data-testid="stSidebarCollapseButton"] span, [data-testid="stSidebarCollapsedControl"] span,
[data-testid="stExpandSidebarButton"] span {{
    font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
    font-feature-settings: "liga"; letter-spacing: normal; text-transform: none;
}}
.stApp {{ background: {BG}; color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1280px; padding: 2.4rem 2rem 4rem; }}
h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.02em; font-weight: 650; }}
hr {{ border-color: {LINE}; margin: 1.6rem 0; }}
code, .mono {{ font-family: {MONO} !important; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] > div {{ padding-top: .6rem; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
    width: 100%; padding: 9px 12px; border-radius: 8px; cursor: pointer;
    transition: background .15s ease;
}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: #F1F5F9; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 14px; font-weight: 500; color: #334155; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: {ACCENT_SOFT}; box-shadow: inset 3px 0 0 {ACCENT};
}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: {ACCENT_DK}; font-weight: 600; }}

.bh-brand {{ display:flex; align-items:center; gap:10px; padding: 4px 4px 18px; }}
.bh-logo {{ width:32px; height:32px; border-radius:9px; background:{ACCENT}; color:#fff;
    display:grid; place-items:center; font-size:17px; }}
.bh-brand b {{ font-size:17px; letter-spacing:-.02em; color:{INK}; display:block; line-height:1.1; }}
.bh-brand span {{ font-size:12px; color:{MUTED}; }}
.bh-navlabel {{ font-size:12px; font-weight:600; color:{MUTED}; padding: 4px 6px 6px; }}
.bh-side-stat {{ display:flex; justify-content:space-between; font-size:13px; padding:6px 6px; color:{MUTED}; }}
.bh-side-stat b {{ font-family:{MONO}; color:{INK}; font-weight:500; }}
.bh-badge {{ margin-top:14px; padding:12px; border:1px solid {LINE}; border-radius:10px; background:{BG};
    font-size:12px; line-height:1.5; color:{MUTED}; }}
.bh-badge b {{ color:{INK}; font-weight:600; }}
.bh-dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; background:{ACCENT}; margin-right:6px; }}

/* ---------- page header ---------- */
.bh-head {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px;
    flex-wrap:wrap; margin-bottom:22px; }}
.bh-title {{ font-size:30px; margin:0; padding:0; }}
.bh-sub {{ color:{MUTED}; margin:4px 0 0; font-size:15px; }}
.bh-chip {{ font-family:{MONO}; font-size:12px; color:{ACCENT_DK}; background:{ACCENT_SOFT};
    border:1px solid #99F6E4; padding:5px 10px; border-radius:999px; white-space:nowrap; }}

/* ---------- cards (st.container(border=True, key="card_*")) ---------- */
div[class*="st-key-card"] {{
    background:#FFFFFF; border:1px solid {LINE}; border-radius:14px;
    padding: 10px 14px 6px; box-shadow: 0 1px 2px rgba(15,23,42,.04);
}}
.bh-ct {{ display:flex; justify-content:space-between; align-items:baseline; margin: 2px 0 6px; }}
.bh-ct b {{ font-size:15px; font-weight:600; color:{INK}; }}
.bh-ct span {{ font-size:12px; color:{MUTED}; }}

/* ---------- metric tiles ---------- */
.bh-tile {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:14px; padding:16px 18px;
    box-shadow: 0 1px 2px rgba(15,23,42,.04); height:100%; }}
.bh-label {{ font-size:13px; color:{MUTED}; font-weight:500; }}
.bh-value {{ font-family:{MONO}; font-size:28px; font-weight:600; letter-spacing:-.03em; margin-top:6px; color:{INK}; }}
.bh-value small {{ font-size:14px; color:{MUTED}; font-weight:500; margin-left:4px; letter-spacing:0; }}
.bh-note {{ font-size:12px; color:{MUTED}; margin-top:4px; }}
.bh-bar {{ height:6px; background:#F1F5F9; border-radius:99px; margin-top:12px; overflow:hidden; }}
.bh-bar i {{ display:block; height:100%; border-radius:99px; }}

/* ---------- status pill + callouts ---------- */
.bh-pill {{ display:inline-flex; align-items:center; gap:7px; font-size:13px; font-weight:600;
    padding:5px 12px; border-radius:999px; border:1px solid; }}
.bh-pill i {{ width:7px; height:7px; border-radius:50%; display:inline-block; }}
.bh-callout {{ border:1px solid; border-radius:12px; padding:14px 16px; margin:10px 0; font-size:14px; line-height:1.55; }}
.bh-callout b {{ display:block; font-size:14px; margin-bottom:2px; }}
.bh-callout code, .bh-chipcol {{ font-family:{MONO}; font-size:12px; background:rgba(255,255,255,.75);
    border:1px solid rgba(0,0,0,.08); padding:1px 7px; border-radius:6px; margin-right:4px; }}

/* ---------- schema table ---------- */
.bh-schema {{ width:100%; border-collapse:collapse; font-size:13px; margin:4px 0 8px; }}
.bh-schema th {{ text-align:left; font-weight:500; color:{MUTED}; padding:8px 6px; border-bottom:1px solid {LINE}; }}
.bh-schema td {{ padding:10px 6px; border-bottom:1px solid #F1F5F9; vertical-align:top; color:#334155; }}
.bh-schema tr:last-child td {{ border-bottom:0; }}
.bh-schema td:first-child {{ font-family:{MONO}; color:{INK}; font-weight:500; white-space:nowrap; }}
.bh-type {{ font-family:{MONO}; font-size:12px; color:{ACCENT_DK}; background:{ACCENT_SOFT};
    padding:1px 7px; border-radius:6px; }}
.bh-ok {{ color:#059669; font-weight:700; }} .bh-bad {{ color:#E11D48; font-weight:700; }}

/* ---------- native widgets ---------- */
[data-testid="stWidgetLabel"] p {{ font-size:13px; font-weight:500; color:{MUTED}; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div {{
    background:#FFFFFF !important; border:1px solid {LINE} !important; border-radius:10px !important; color:{INK} !important; }}
[data-baseweb="select"] * {{ color:{INK}; font-family:{MONO}; font-size:14px; }}
[data-testid="stFileUploaderDropzone"] {{
    border:1.5px dashed #5EEAD4; background:{ACCENT_SOFT}; border-radius:14px; padding:2.2rem 1rem;
    transition: background .15s ease, border-color .15s ease; }}
[data-testid="stFileUploaderDropzone"]:hover {{ background:#CCFBF1; border-color:{ACCENT}; }}
[data-testid="stFileUploaderDropzone"] * {{ color:#334155; }}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
    background:{ACCENT}; border:1px solid {ACCENT_DK}; color:#fff; border-radius:10px; font-weight:600; }}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{ background:{ACCENT_DK}; border-color:{ACCENT_DK}; }}
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {{
    background:#fff; border:1px solid {LINE}; color:{INK}; border-radius:10px; font-weight:500; }}
button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover {{ border-color:{ACCENT}; color:{ACCENT_DK}; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:12px; overflow:hidden; }}

/* st.metric on pages that still use it */
[data-testid="stMetric"] {{ background:#fff; border:1px solid {LINE}; border-radius:14px; padding:16px 18px;
    box-shadow:0 1px 2px rgba(15,23,42,.04); }}
[data-testid="stMetricLabel"] p {{ color:{MUTED}; font-size:13px; }}
[data-testid="stMetricValue"] {{ font-family:{MONO}; color:{INK}; font-weight:600; }}

@media (max-width: 768px) {{
    .block-container {{ padding: 1.2rem 1rem 3rem; }}
    .bh-title {{ font-size:24px; }}
    .bh-value {{ font-size:24px; }}
}}
</style>
""", unsafe_allow_html=True)


# ============================================================
# UI HELPERS
# ============================================================

def html(s):
    st.markdown(s, unsafe_allow_html=True)


def card(name):
    return st.container(border=True, key=f"card_{name}")


def card_title(title, hint=""):
    html(f'<div class="bh-ct"><b>{title}</b><span>{hint}</span></div>')


def page_header(title, sub, chip=""):
    chip_html = f'<span class="bh-chip">{chip}</span>' if chip else ""
    html(f'<div class="bh-head"><div><h1 class="bh-title">{title}</h1>'
         f'<p class="bh-sub">{sub}</p></div>{chip_html}</div>')


def tile(label, value, unit="", note="", color=""):
    style = f' style="color:{color}"' if color else ""
    note_html = f'<div class="bh-note">{note}</div>' if note else ""
    return (f'<div class="bh-tile"><div class="bh-label">{label}</div>'
            f'<div class="bh-value"{style}>{value}<small>{unit}</small></div>{note_html}</div>')


def pill(band):
    return (f'<span class="bh-pill" style="background:{band["bg"]};color:{band["fg"]};'
            f'border-color:{band["bd"]}"><i style="background:{band["fg"]}"></i>{band["label"]}</span>')


def callout(kind, title, body=""):
    c = {"error": BANDS["eol"], "warn": BANDS["degraded"], "ok": BANDS["healthy"],
         "info": dict(fg=ACCENT_DK, bg=ACCENT_SOFT, bd="#99F6E4")}[kind]
    html(f'<div class="bh-callout" style="background:{c["bg"]};border-color:{c["bd"]};color:{c["fg"]}">'
         f'<b>{title}</b>{body}</div>')


def soh_gauge(value, band):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number={"suffix": "%", "valueformat": ".1f",
                "font": {"size": 44, "family": MONO, "color": INK}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0,
                     "tickvals": [0, DEGRADED_MIN, HEALTHY_MIN, 100],
                     "tickfont": {"family": MONO, "size": 11, "color": MUTED}},
            "bar": {"color": band["fg"], "thickness": 0.22},
            "bgcolor": "#FFFFFF", "borderwidth": 0,
            "steps": [
                {"range": [0, DEGRADED_MIN], "color": BANDS["eol"]["zone"]},
                {"range": [DEGRADED_MIN, HEALTHY_MIN], "color": BANDS["degraded"]["zone"]},
                {"range": [HEALTHY_MIN, 100], "color": BANDS["healthy"]["zone"]},
            ]}))
    fig.update_layout(height=250, margin=dict(l=28, r=28, t=24, b=0))
    return fig


def rul_gauge(value):
    rul_max = max(130, int(value * 1.15) + 1)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number={"suffix": " cycles", "valueformat": ".0f",
                "font": {"size": 34, "family": MONO, "color": INK}},
        gauge={
            "axis": {"range": [0, rul_max], "tickwidth": 0,
                     "tickfont": {"family": MONO, "size": 11, "color": MUTED}},
            "bar": {"color": ACCENT, "thickness": 0.22},
            "bgcolor": "#FFFFFF", "borderwidth": 0,
            "steps": [
                {"range": [0, rul_max * 0.25], "color": BANDS["eol"]["zone"]},
                {"range": [rul_max * 0.25, rul_max * 0.6], "color": BANDS["degraded"]["zone"]},
                {"range": [rul_max * 0.6, rul_max], "color": BANDS["healthy"]["zone"]},
            ]}))
    fig.update_layout(height=250, margin=dict(l=28, r=28, t=24, b=0))
    return fig


# ============================================================
# LOAD DATA AND MODELS  (unchanged)
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    soh_model = joblib.load(SOH_MODEL_PATH)
    soh_metadata = joblib.load(SOH_METADATA_PATH)
    rul_package = joblib.load(RUL_MODEL_PATH)
    return soh_model, soh_metadata, rul_package


df = load_data()
soh_model, soh_metadata, rul_package = load_models()

soh_features = soh_metadata["features"]
rul_model = rul_package["model"]
rul_features = rul_package["features"]


# ============================================================
# SIDEBAR
# ============================================================

NAV_ICONS = {
    "Dashboard": "▦",
    "New Battery Testing": "⇪",
    "Analysis": "∿",
    "Model Performance": "◎",
    "Dataset Explorer": "☰",
}

with st.sidebar:
    html('<div class="bh-brand"><div class="bh-logo">⚡</div>'
         '<div><b>BatHealth</b><span>Battery intelligence</span></div></div>')
    html('<div class="bh-navlabel">Workspace</div>')

    page = st.radio(
        "Navigation",
        list(NAV_ICONS),
        format_func=lambda p: f"{NAV_ICONS[p]}   {p}",
        label_visibility="collapsed"
    )

    html('<div style="height:18px"></div><div class="bh-navlabel">Dataset</div>')
    html(f'<div class="bh-side-stat">Battery cells<b>{df["battery_id"].nunique()}</b></div>'
         f'<div class="bh-side-stat">Cycle records<b>{len(df):,}</b></div>')
    html(f'<div class="bh-badge"><span class="bh-dot"></span><b>NASA Prognostics dataset</b><br>'
         f'Model trained on {df["battery_id"].nunique()} Li-ion cells · '
         f'leave-one-battery-out validated. Experimental estimates.</div>')


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    page_header(
        "Dashboard",
        "State of health and remaining useful life, estimated per cycle.",
        chip="NASA Li-ion · 2.00 Ah nominal"
    )

    # --- selectors -------------------------------------------------
    battery_ids = sorted(df["battery_id"].unique())

    with card("select"):
        col1, col2, col3 = st.columns([1, 1, 1.6])

        with col1:
            selected_battery = st.selectbox("Battery", battery_ids)

        battery_df = df[df["battery_id"] == selected_battery].copy()

        with col2:
            selected_cycle = st.selectbox(
                "Cycle", battery_df["cycle_number"].tolist()
            )

        cycle_data = battery_df[
            battery_df["cycle_number"] == selected_cycle
        ].iloc[0]

        with col3:
            html(f'<div class="bh-label" style="margin-top:2px">Selected</div>'
                 f'<div class="mono" style="font-size:20px;font-weight:600;margin-top:6px">'
                 f'{selected_battery} <span style="color:{MUTED};font-weight:400">· cycle {selected_cycle}</span></div>'
                 f'<div class="bh-note mono">{battery_df["cycle_number"].min()}–'
                 f'{battery_df["cycle_number"].max()} cycles available</div>')

    # --- SOH prediction (unchanged) --------------------------------
    soh_input = pd.DataFrame(
        [cycle_data[soh_features].to_dict()], columns=soh_features
    )
    predicted_soh = float(soh_model.predict(soh_input)[0])
    measured_soh = float(cycle_data["capacity_ah"] / 2.0 * 100)
    soh_difference = predicted_soh - measured_soh

    # --- RUL prediction (unchanged) --------------------------------
    rul_supported = selected_battery in rul_package["battery_ids"]
    predicted_rul = None

    if rul_supported:
        historical = battery_df[battery_df["cycle_number"] <= selected_cycle].copy()
        historical["capacity_rolling_mean"] = (
            historical["capacity_ah"].rolling(window=rul_package["rolling_window"]).mean()
        )
        historical["temperature_rolling_mean"] = (
            historical["mean_temperature"].rolling(window=rul_package["rolling_window"]).mean()
        )
        latest = historical.iloc[-1]

        if not latest[rul_features].isna().any():
            rul_input = pd.DataFrame(
                [latest[rul_features].to_dict()], columns=rul_features
            )
            predicted_rul = max(0.0, float(rul_model.predict(rul_input)[0]))

    band = health_band(predicted_soh)

    st.write("")

    # --- hero row: SOH · RUL · condition ---------------------------
    h1, h2, h3 = st.columns([1.15, 1.15, 1])

    with h1:
        with card("soh"):
            card_title("State of health", "model prediction")
            show_chart(soh_gauge(predicted_soh, band))

    with h2:
        with card("rul"):
            card_title("Remaining useful life", "cycles to end of life")
            if predicted_rul is not None:
                show_chart(rul_gauge(predicted_rul))
            elif not rul_supported:
                st.write("")
                callout("warn", "RUL unavailable",
                        "This battery is not covered by the current RUL model.")
            else:
                st.write("")
                callout("info", "Not enough history",
                        "RUL requires at least 5 historical cycles.")

    with h3:
        with card("cond"):
            card_title("Condition", "")
            html(f'<div style="margin:6px 0 14px">{pill(band)}</div>'
                 f'<div class="bh-label">Measured SOH</div>'
                 f'<div class="bh-value" style="font-size:24px">{measured_soh:.2f}<small>%</small></div>'
                 f'<div class="bh-label" style="margin-top:14px">Prediction difference</div>'
                 f'<div class="bh-value" style="font-size:24px">{soh_difference:+.2f}<small>pp</small></div>'
                 f'<div class="bh-note" style="margin:12px 0 8px">Measured SOH = capacity ÷ 2.00 Ah nominal.</div>')

    st.write("")

    # --- measurement tiles ----------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(tile("Capacity", f"{cycle_data['capacity_ah']:.3f}", "Ah"), unsafe_allow_html=True)
    m2.markdown(tile("Mean voltage", f"{cycle_data['mean_voltage']:.3f}", "V"), unsafe_allow_html=True)
    m3.markdown(tile("Mean current", f"{cycle_data['mean_current']:.3f}", "A"), unsafe_allow_html=True)
    m4.markdown(tile("Mean temperature", f"{cycle_data['mean_temperature']:.2f}", "°C"), unsafe_allow_html=True)

    st.write("")

    # --- degradation curves ---------------------------------------
    t1, t2 = st.columns([1.6, 1])

    with t1:
        with card("trend"):
            card_title("Degradation trend", "SOH vs cycle")

            fig = go.Figure()
            fig.add_hrect(y0=0, y1=DEGRADED_MIN, fillcolor=BANDS["eol"]["zone"],
                          opacity=0.45, line_width=0, layer="below")
            fig.add_trace(go.Scatter(
                x=battery_df["cycle_number"], y=battery_df["soh_percent"],
                mode="lines", name="Measured SOH",
                line=dict(color=ACCENT, width=2.5)
            ))
            fig.add_trace(go.Scatter(
                x=[selected_cycle], y=[predicted_soh],
                mode="markers", name="Predicted SOH",
                marker=dict(color="#FFFFFF", size=13, line=dict(color=band["fg"], width=3))
            ))
            fig.update_layout(height=340, xaxis_title="Cycle number",
                              yaxis_title="SOH (%)", hovermode="x unified")
            show_chart(fig)

    with t2:
        with card("capacity"):
            card_title("Capacity fade", "Ah vs cycle")

            cap = go.Figure()
            cap.add_trace(go.Scatter(
                x=battery_df["cycle_number"], y=battery_df["capacity_ah"],
                mode="lines", name="Capacity", line=dict(color="#2563EB", width=2.5)
            ))
            cap.add_trace(go.Scatter(
                x=[selected_cycle], y=[cycle_data["capacity_ah"]],
                mode="markers", name="Selected",
                marker=dict(color="#FFFFFF", size=11, line=dict(color="#2563EB", width=3))
            ))
            cap.update_layout(height=340, xaxis_title="Cycle number",
                              yaxis_title="Capacity (Ah)", showlegend=False,
                              hovermode="x unified")
            show_chart(cap)

    st.caption(
        BAND_NOTE + " RUL is an experimental estimate in cycles, "
        "not a guaranteed calendar lifespan."
    )


# ============================================================
# NEW BATTERY TESTING  (CSV upload & prediction)
# ============================================================

REQUIRED_SCHEMA = [
    ("cycle_number",     "int",   "—",  "Cycle index. Unique, one row per cycle."),
    ("capacity_ah",      "float", "Ah", "Discharge capacity for the cycle."),
    ("mean_voltage",     "float", "V",  "Mean terminal voltage."),
    ("mean_current",     "float", "A",  "Mean current."),
    ("mean_temperature", "float", "°C", "Mean cell temperature."),
]
required_columns = [r[0] for r in REQUIRED_SCHEMA]

if page == "New Battery Testing":

    page_header(
        "New battery testing",
        "Check your CSV against the schema, upload it, then generate SOH and RUL predictions.",
        chip="Experimental · unseen batteries"
    )

    left, right = st.columns([1, 1.15], gap="large")

    # ---- uploader (rendered first so the schema card can show live status)
    with right:
        with card("upload"):
            card_title("2 · Upload cycling data", "CSV only")
            uploaded_file = st.file_uploader(
                "Upload battery CSV",
                type=["csv"],
                key="new_battery_csv",
                label_visibility="collapsed"
            )

    test_df, read_error = None, None
    col_state = {}

    if uploaded_file is not None:
        try:
            test_df = pd.read_csv(uploaded_file)
            for c in required_columns:
                if c not in test_df.columns:
                    col_state[c] = "missing"
                elif pd.to_numeric(test_df[c], errors="coerce").isna().any():
                    col_state[c] = "invalid"
                else:
                    col_state[c] = "ok"
        except Exception as e:
            read_error = str(e)

    # ---- schema checklist
    with left:
        with card("schema"):
            card_title("1 · Required CSV schema", "5 numeric columns")

            rows = ""
            for name, dtype, unit, desc in REQUIRED_SCHEMA:
                state = col_state.get(name)
                mark = {"ok": '<span class="bh-ok">✓</span>',
                        "missing": '<span class="bh-bad">✕</span>',
                        "invalid": '<span class="bh-bad">!</span>'}.get(state, '<span style="color:#CBD5E1">○</span>')
                rows += (f'<tr><td>{mark}&nbsp; {name}</td><td><span class="bh-type">{dtype}</span></td>'
                         f'<td class="mono">{unit}</td><td>{desc}</td></tr>')

            html('<table class="bh-schema"><tr><th>Column</th><th>Type</th><th>Unit</th><th>Description</th></tr>'
                 f'{rows}</table>')

            sample_battery = sorted(df["battery_id"].unique())[0]
            sample_csv = (
                df[df["battery_id"] == sample_battery][required_columns]
                .head(15).to_csv(index=False)
            )
            st.download_button(
                "Download sample template (CSV)",
                data=sample_csv,
                file_name="bathealth_sample_template.csv",
                mime="text/csv",
                key="sample_template_download"
            )
            st.write("")

    st.write("")

    # ---- validation + preview + run (original checks, same order)
    if read_error:
        callout("error", "Could not read this file", f"{read_error}")

    elif test_df is not None:
        try:
            missing_columns = [c for c in required_columns if c not in test_df.columns]

            with card("preview"):
                card_title("Dataset preview", f"first 10 of {len(test_df):,} rows")
                st.dataframe(test_df.head(10), use_container_width=True)

            if missing_columns:
                chips = "".join(f'<span class="bh-chipcol">{c}</span>' for c in missing_columns)
                found = ", ".join(f"<code>{c}</code>" for c in test_df.columns[:8])
                callout("error", "Columns don't match the required schema",
                        f"Missing: {chips}<br>Found in your file: {found}<br>"
                        "Rename or add the missing columns, or start from the sample template.")

            elif test_df.empty:
                callout("error", "The uploaded dataset is empty",
                        "Add at least one row per cycle and upload again.")

            elif test_df[required_columns].isna().any().any():
                callout("error", "Missing values detected",
                        "Fill or remove empty cells in the required columns, then upload again.")

            elif not test_df[required_columns].apply(
                lambda col: pd.to_numeric(col, errors="coerce").notna().all()
            ).all():
                callout("error", "Non-numeric values detected",
                        "Every required column must contain numbers only.")

            elif test_df["cycle_number"].duplicated().any():
                callout("error", "Duplicate cycle numbers",
                        "Provide exactly one row per cycle.")

            else:
                test_df = test_df.sort_values("cycle_number").reset_index(drop=True)

                callout("ok", "File passed validation",
                        "All 5 required columns are present, numeric and unique per cycle.")

                i1, i2, i3 = st.columns(3)
                i1.markdown(tile("Cycles", f"{len(test_df):,}"), unsafe_allow_html=True)
                i2.markdown(tile("First cycle", f"{int(test_df['cycle_number'].min())}"), unsafe_allow_html=True)
                i3.markdown(tile("Last cycle", f"{int(test_df['cycle_number'].max())}"), unsafe_allow_html=True)
                st.write("")

                if st.button("Generate battery predictions", type="primary"):

                    # SOH PREDICTION (unchanged)
                    soh_input = test_df[soh_features].copy()
                    test_df["predicted_soh_percent"] = soh_model.predict(soh_input)

                    # RUL FEATURE ENGINEERING (unchanged)
                    window = rul_package["rolling_window"]
                    test_df["capacity_rolling_mean"] = (
                        test_df["capacity_ah"].rolling(window=window).mean()
                    )
                    test_df["temperature_rolling_mean"] = (
                        test_df["mean_temperature"].rolling(window=window).mean()
                    )

                    valid_rul_rows = test_df[rul_features].notna().all(axis=1)
                    test_df["predicted_rul_cycles"] = float("nan")

                    if valid_rul_rows.any():
                        rul_input = test_df.loc[valid_rul_rows, rul_features]
                        rul_predictions = rul_model.predict(rul_input)
                        test_df.loc[valid_rul_rows, "predicted_rul_cycles"] = rul_predictions
                        test_df["predicted_rul_cycles"] = (
                            test_df["predicted_rul_cycles"].clip(lower=0)
                        )

                    st.session_state["new_battery_predictions"] = test_df.copy()
                    callout("ok", "Predictions generated", "Results are shown below.")

        except Exception as e:
            callout("error", "Error processing uploaded file", f"{e}")



# ============================================================
# BATTERY ANALYTICS STUDIO
# ============================================================

if page == "Analysis":

    page_header("Analysis", "Explore battery aging patterns and measurement relationships.")

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    battery_options = sorted(df["battery_id"].unique())

    selected_batteries = st.multiselect(
        "Select batteries",
        options=battery_options,
        default=battery_options
    )

    if not selected_batteries:
        st.warning("Select at least one battery to continue.")
        st.stop()

    analysis_df = df[
        df["battery_id"].isin(selected_batteries)
    ].copy()

    min_cycle = int(analysis_df["cycle_number"].min())
    max_cycle = int(analysis_df["cycle_number"].max())

    cycle_range = st.slider(
        "Cycle range",
        min_value=min_cycle,
        max_value=max_cycle,
        value=(min_cycle, max_cycle)
    )

    analysis_df = analysis_df[
        analysis_df["cycle_number"].between(
            cycle_range[0], cycle_range[1]
        )
    ]

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Analysis Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Batteries Selected", len(selected_batteries))
    c2.metric("Cycles Analyzed", len(analysis_df))
    c3.metric(
        "Average SOH",
        f"{analysis_df['soh_percent'].mean():.2f}%"
    )

    # --------------------------------------------------------
    # SOH DEGRADATION
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### State of Health Degradation")

    soh_fig = go.Figure()

    for battery in selected_batteries:

        battery_data = analysis_df[
            analysis_df["battery_id"] == battery
        ]

        soh_fig.add_trace(go.Scatter(
            x=battery_data["cycle_number"],
            y=battery_data["soh_percent"],
            mode="lines",
            name=battery
        ))

    soh_fig.update_layout(
        height=450,
        xaxis_title="Cycle Number",
        yaxis_title="SOH (%)",
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    show_chart(soh_fig, use_container_width=True)

    # --------------------------------------------------------
    # CAPACITY DEGRADATION
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Capacity Degradation")

    capacity_fig = go.Figure()

    for battery in selected_batteries:

        battery_data = analysis_df[
            analysis_df["battery_id"] == battery
        ]

        capacity_fig.add_trace(go.Scatter(
            x=battery_data["cycle_number"],
            y=battery_data["capacity_ah"],
            mode="lines",
            name=battery
        ))

    capacity_fig.update_layout(
        height=400,
        xaxis_title="Cycle Number",
        yaxis_title="Capacity (Ah)",
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    show_chart(capacity_fig, use_container_width=True)

    # --------------------------------------------------------
    # TEMPERATURE VS SOH
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Temperature vs. SOH")

    temp_fig = go.Figure()

    for battery in selected_batteries:

        battery_data = analysis_df[
            analysis_df["battery_id"] == battery
        ]

        temp_fig.add_trace(go.Scatter(
            x=battery_data["mean_temperature"],
            y=battery_data["soh_percent"],
            mode="markers",
            name=battery,
            marker=dict(size=7)
        ))

    temp_fig.update_layout(
        height=400,
        xaxis_title="Mean Temperature (°C)",
        yaxis_title="SOH (%)",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    show_chart(temp_fig, use_container_width=True)

    # --------------------------------------------------------
    # VOLTAGE VS SOH
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Voltage vs. SOH")

    voltage_fig = go.Figure()

    for battery in selected_batteries:

        battery_data = analysis_df[
            analysis_df["battery_id"] == battery
        ]

        voltage_fig.add_trace(go.Scatter(
            x=battery_data["mean_voltage"],
            y=battery_data["soh_percent"],
            mode="markers",
            name=battery,
            marker=dict(size=7)
        ))

    voltage_fig.update_layout(
        height=400,
        xaxis_title="Mean Voltage (V)",
        yaxis_title="SOH (%)",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    show_chart(voltage_fig, use_container_width=True)

    # --------------------------------------------------------
    # BATTERY COMPARISON
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Battery Comparison")

    comparison = (
        analysis_df.groupby("battery_id")
        .agg(
            Average_SOH=("soh_percent", "mean"),
            Minimum_SOH=("soh_percent", "min"),
            Maximum_SOH=("soh_percent", "max"),
            Average_Capacity=("capacity_ah", "mean"),
            Average_Temperature=("mean_temperature", "mean"),
            Cycles_Analyzed=("cycle_number", "count")
        )
        .round(2)
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    st.markdown("---")

    st.download_button(
        "Download Analysis Data",
        data=analysis_df.to_csv(index=False),
        file_name="bathealth_analysis.csv",
        mime="text/csv"
    )


# ============================================================
# MODEL PERFORMANCE & VALIDATION
# ============================================================

if page == "Model Performance":

    page_header("Model performance", "Leave-one-battery-out validation results.")

    # --------------------------------------------------------
    # LOAD VALIDATION METRICS
    # --------------------------------------------------------

    soh_metrics = pd.read_csv("results/final_soh_metrics.csv")
    rul_metrics = pd.read_csv("results/final_rul_metrics.csv")

    # --------------------------------------------------------
    # SOH PERFORMANCE
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("## SOH Model Performance")

    soh_mae = soh_metrics["MAE"].mean()
    soh_rmse = soh_metrics["RMSE"].mean()
    soh_r2 = soh_metrics["R2"].mean()

    c1, c2, c3 = st.columns(3)

    c1.metric("Average MAE", f"{soh_mae:.2f} pp")
    c2.metric("Average RMSE", f"{soh_rmse:.2f} pp")
    c3.metric("Average R²", f"{soh_r2:.3f}")

    st.markdown("### Battery-wise SOH Validation")

    soh_fig = go.Figure()

    soh_fig.add_trace(go.Bar(
        x=soh_metrics["battery_id"],
        y=soh_metrics["MAE"],
        name="MAE",
        marker_color=ACCENT
    ))

    soh_fig.update_layout(
        height=350,
        xaxis_title="Test Battery",
        yaxis_title="MAE (percentage points)",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    show_chart(soh_fig, use_container_width=True)

    st.dataframe(
        soh_metrics.round(3),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # RUL PERFORMANCE
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("## RUL Model Performance")

    rul_mae = rul_metrics["MAE"].mean()
    rul_rmse = rul_metrics["RMSE"].mean()
    rul_r2 = rul_metrics["R2"].mean()

    c1, c2, c3 = st.columns(3)

    c1.metric("Average MAE", f"{rul_mae:.2f} cycles")
    c2.metric("Average RMSE", f"{rul_rmse:.2f} cycles")
    c3.metric("Average R²", f"{rul_r2:.3f}")

    st.markdown("### Battery-wise RUL Validation")

    rul_fig = go.Figure()

    rul_fig.add_trace(go.Bar(
        x=rul_metrics["test_battery"],
        y=rul_metrics["MAE"],
        name="MAE",
        marker_color="#94A3B8"
    ))

    rul_fig.update_layout(
        height=350,
        xaxis_title="Test Battery",
        yaxis_title="MAE (cycles)",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    show_chart(rul_fig, use_container_width=True)

    st.dataframe(
        rul_metrics.round(3),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # VALIDATION EXPLANATION
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("## Validation Method")

    st.markdown("""
    ### Leave-One-Battery-Out (LOBO)

    Each battery is held out as a test battery while the model
    is trained on the remaining batteries.

    This process evaluates how well the model generalizes to a
    battery that was not included in its training data.

    **SOH validation:** Four batteries were evaluated.

    **RUL validation:** Three batteries were evaluated because
    B0007 did not reach the defined end-of-life threshold
    in the available dataset.
    """)

    st.info(
        "These metrics estimate generalization across the "
        "available NASA laboratory batteries. They do not "
        "establish accuracy on arbitrary real-world EV batteries."
    )

    # --------------------------------------------------------
    # DOWNLOAD METRICS
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("## Export Validation Results")

    c1, c2 = st.columns(2)

    c1.download_button(
        "Download SOH Metrics",
        data=soh_metrics.to_csv(index=False),
        file_name="soh_validation_metrics.csv",
        mime="text/csv"
    )

    c2.download_button(
        "Download RUL Metrics",
        data=rul_metrics.to_csv(index=False),
        file_name="rul_validation_metrics.csv",
        mime="text/csv"
    )



# ============================================================
# DATASET EXPLORER
# ============================================================

if page == "Dataset Explorer":

    page_header("Dataset explorer", "Explore and inspect the NASA battery aging dataset.")

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        battery_options = sorted(df["battery_id"].unique())

        selected_battery = st.selectbox(
            "Select Battery",
            ["All Batteries"] + battery_options
        )

    with col2:
        available_columns = df.columns.tolist()

        selected_columns = st.multiselect(
            "Select Columns",
            available_columns,
            default=available_columns
        )

    # --------------------------------------------------------
    # BATTERY FILTER
    # --------------------------------------------------------

    explorer_df = df.copy()

    if selected_battery != "All Batteries":
        explorer_df = explorer_df[
            explorer_df["battery_id"] == selected_battery
        ]

    if explorer_df.empty:
        st.warning("No records available.")
        st.stop()

    # --------------------------------------------------------
    # CYCLE FILTER
    # --------------------------------------------------------

    min_cycle = int(explorer_df["cycle_number"].min())
    max_cycle = int(explorer_df["cycle_number"].max())

    cycle_range = st.slider(
        "Filter Cycle Range",
        min_value=min_cycle,
        max_value=max_cycle,
        value=(min_cycle, max_cycle)
    )

    explorer_df = explorer_df[
        explorer_df["cycle_number"].between(
            cycle_range[0], cycle_range[1]
        )
    ]

    # --------------------------------------------------------
    # DATASET SUMMARY
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Records", len(explorer_df))
    c2.metric(
        "Batteries",
        explorer_df["battery_id"].nunique()
    )
    c3.metric(
        "Average SOH",
        f"{explorer_df['soh_percent'].mean():.2f}%"
    )

    # --------------------------------------------------------
    # DATA TABLE
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Battery Cycle Records")

    if not selected_columns:
        st.warning("Select at least one column.")
    else:
        st.dataframe(
            explorer_df[selected_columns],
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # DATA DISTRIBUTION
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### SOH Distribution")

    soh_hist = go.Figure()

    soh_hist.add_trace(go.Histogram(
        x=explorer_df["soh_percent"],
        nbinsx=30,
        marker_color=ACCENT,
        name="SOH"
    ))

    soh_hist.update_layout(
        height=350,
        xaxis_title="SOH (%)",
        yaxis_title="Number of Cycles",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    show_chart(soh_hist, use_container_width=True)

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Export Dataset")

    st.download_button(
        "Download Filtered Dataset",
        data=explorer_df.to_csv(index=False),
        file_name="bathealth_filtered_dataset.csv",
        mime="text/csv",
        type="primary"
    )



# ============================================================
# BATTERY TESTING RESULTS REPORT
# ============================================================

if page == "New Battery Testing" and "new_battery_predictions" in st.session_state:

    result_df = st.session_state["new_battery_predictions"].copy()

    latest = result_df.iloc[-1]
    latest_soh = float(latest["predicted_soh_percent"])
    latest_rul = latest["predicted_rul_cycles"]
    band = health_band(latest_soh)

    st.markdown("---")
    page_header(
        "Prediction results",
        "Latest-cycle assessment from the trained SOH and RUL models.",
        chip=f"{len(result_df):,} cycles analysed"
    )

    # ---- summary row -------------------------------------------------
    s1, s2, s3 = st.columns([1.3, 1, 1])

    bar_w = max(0.0, min(100.0, latest_soh))
    s1.markdown(
        f'<div class="bh-tile"><div style="display:flex;justify-content:space-between;align-items:center">'
        f'<span class="bh-label">Predicted SOH</span>{pill(band)}</div>'
        f'<div class="bh-value" style="font-size:40px;color:{band["fg"]}">{latest_soh:.2f}<small>%</small></div>'
        f'<div class="bh-bar"><i style="width:{bar_w}%;background:{band["fg"]}"></i></div></div>',
        unsafe_allow_html=True
    )

    if pd.notna(latest_rul):
        s2.markdown(tile("Estimated RUL", f"{latest_rul:.1f}", "cycles",
                         "Until end-of-life criterion"), unsafe_allow_html=True)
    else:
        s2.markdown(tile("Estimated RUL", "—", "", "Insufficient history"), unsafe_allow_html=True)

    s3.markdown(tile("Latest capacity", f"{latest['capacity_ah']:.3f}", "Ah",
                     f"{latest['mean_voltage']:.3f} V · {latest['mean_temperature']:.2f} °C"),
                unsafe_allow_html=True)

    st.caption(BAND_NOTE)
    st.write("")

    # ---- SOH chart ---------------------------------------------------
    result_df["measured_soh_percent"] = result_df["capacity_ah"] / 2.0 * 100

    with card("res_soh"):
        card_title("State of health analysis", "measured vs predicted")
        soh_fig = go.Figure()
        soh_fig.add_hrect(y0=0, y1=DEGRADED_MIN, fillcolor=BANDS["eol"]["zone"],
                          opacity=0.45, line_width=0, layer="below")
        soh_fig.add_trace(go.Scatter(
            x=result_df["cycle_number"], y=result_df["measured_soh_percent"],
            mode="lines", name="Measured SOH",
            line=dict(color="#94A3B8", width=2)
        ))
        soh_fig.add_trace(go.Scatter(
            x=result_df["cycle_number"], y=result_df["predicted_soh_percent"],
            mode="lines", name="Predicted SOH",
            line=dict(color=ACCENT, width=3)
        ))
        soh_fig.update_layout(height=380, xaxis_title="Cycle number",
                              yaxis_title="SOH (%)", hovermode="x unified")
        show_chart(soh_fig)

    st.write("")

    # ---- RUL chart ---------------------------------------------------
    with card("res_rul"):
        card_title("Remaining useful life analysis", "cycles")
        rul_fig = go.Figure()
        rul_fig.add_trace(go.Scatter(
            x=result_df["cycle_number"], y=result_df["predicted_rul_cycles"],
            mode="lines", name="Predicted RUL",
            line=dict(color=ACCENT, width=3)
        ))
        # Reference RUL only exists if the uploaded CSV contains it
        if "rul_cycles" in result_df.columns:
            rul_fig.add_trace(go.Scatter(
                x=result_df["cycle_number"], y=result_df["rul_cycles"],
                mode="lines", name="Reference RUL",
                line=dict(color="#94A3B8", width=2, dash="dash")
            ))
        rul_fig.update_layout(height=380, xaxis_title="Cycle number",
                              yaxis_title="Remaining cycles", hovermode="x unified")
        show_chart(rul_fig)

    st.write("")

    st.download_button(
        label="Download battery testing report",
        data=result_df.to_csv(index=False),
        file_name="bathealth_testing_report.csv",
        mime="text/csv",
        type="primary"
    )