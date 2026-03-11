"""
app.py  –  FraudShield: Real-Time Financial Fraud Detection & Analytics Platform
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import numpy as np
from database import create_database, insert_transaction, fetch_all_transactions

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME COLORS  (use rgba() for transparent fills – Plotly requires this)
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    "red":        "#ef4444",
    "red_fill":   "rgba(239,68,68,0.15)",
    "green":      "#22c55e",
    "green_fill": "rgba(34,197,94,0.15)",
    "blue":       "#3b82f6",
    "blue_fill":  "rgba(59,130,246,0.15)",
    "amber":      "#f59e0b",
    "amber_fill": "rgba(245,158,11,0.13)",
    "purple":     "#8b5cf6",
    "bg":         "#0f172a",
    "card":       "#1e293b",
    "border":     "#334155",
    "text":       "#f1f5f9",
    "muted":      "#94a3b8",
}

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
    html, body, [data-testid="stAppViewContainer"] {{
        background-color: {COLORS['bg']};
        color: {COLORS['text']};
        font-family: 'Inter', sans-serif;
    }}
    [data-testid="stSidebar"] {{
        background-color: {COLORS['card']};
        border-right: 1px solid {COLORS['border']};
    }}
    .metric-card {{
        background: {COLORS['card']};
        border: 1px solid {COLORS['border']};
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
    }}
    .metric-value {{ font-size: 2rem; font-weight: 700; }}
    .metric-label {{ font-size: 0.85rem; color: {COLORS['muted']}; margin-top: 4px; }}
    .fraud-badge {{
        background: {COLORS['red']};
        color: white;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }}
    .legit-badge {{
        background: {COLORS['green']};
        color: white;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: {COLORS['card']};
        border-radius: 10px;
        padding: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent;
        border-radius: 8px;
        color: {COLORS['muted']};
        font-weight: 500;
    }}
    .stTabs [aria-selected="true"] {{
        background: {COLORS['blue']};
        color: white !important;
    }}
    .section-title {{
        font-size: 1.2rem;
        font-weight: 600;
        margin: 16px 0 12px;
        color: {COLORS['text']};
    }}
    .predict-box {{
        background: {COLORS['card']};
        border: 1px solid {COLORS['border']};
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY CHART LAYOUT DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=COLORS["text"], family="Inter"),
    margin=dict(t=40, b=40, l=40, r=20),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)

def apply_layout(fig, title=""):
    fig.update_layout(**CHART_LAYOUT, title=title)
    fig.update_xaxes(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"])
    fig.update_yaxes(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"])
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# INIT DATABASE
# ─────────────────────────────────────────────────────────────────────────────
create_database()

# ─────────────────────────────────────────────────────────────────────────────
# LOAD ASSETS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("data/transactions_large.csv")

@st.cache_resource
def load_models():
    log_model  = joblib.load("model/logistic_model.pkl")
    rf_model   = joblib.load("model/rf_model.pkl")
    lin_model  = joblib.load("model/linear_model.pkl")
    le_loc     = joblib.load("model/le_location.pkl")
    le_dev     = joblib.load("model/le_device.pkl")
    return log_model, rf_model, lin_model, le_loc, le_dev

df = load_data()
log_model, rf_model, lin_model, le_loc, le_dev = load_models()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Dashboard Filters")
    st.markdown("---")

    amount_range = st.slider(
        "Transaction Amount ($)",
        int(df.amount.min()), int(df.amount.max()),
        (10, 9999)
    )

    city_options = sorted(df.location.unique())
    city_filter = st.multiselect("City / Location", city_options, default=city_options)

    device_options = sorted(df.device.unique())
    device_filter = st.multiselect("Device Type", device_options, default=device_options)

    hour_range = st.slider("Hour of Day", 0, 23, (0, 23))

    st.markdown("---")
    st.markdown("## 🔬 Live Fraud Predictor")

    pred_amount   = st.number_input("Amount ($)", min_value=1, max_value=10000, value=500)
    pred_location = st.selectbox("Location", city_options, index=1)
    pred_device   = st.selectbox("Device", device_options)
    pred_hour     = st.slider("Hour", 0, 23, value=14)

    predict_btn = st.button("🔍 Analyze Transaction", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# APPLY FILTERS
# ─────────────────────────────────────────────────────────────────────────────
fdf = df[
    (df.amount  >= amount_range[0]) &
    (df.amount  <= amount_range[1]) &
    (df.location.isin(city_filter if city_filter else city_options)) &
    (df.device.isin(device_filter if device_filter else device_options)) &
    (df.hour    >= hour_range[0]) &
    (df.hour    <= hour_range[1])
]

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("# 🛡️ FraudShield")
st.markdown("*// Real-Time Financial Fraud Detection & Analytics Platform*")

# ─────────────────────────────────────────────────────────────────────────────
# KPI METRICS
# ─────────────────────────────────────────────────────────────────────────────
total       = len(fdf)
fraud_count = int(fdf.is_fraud.sum())
legit_count = total - fraud_count
fraud_rate  = fdf.is_fraud.mean() * 100
avg_fraud_amt = fdf[fdf.is_fraud == 1].amount.mean() if fraud_count else 0

c1, c2, c3, c4, c5 = st.columns(5)

def kpi(col, icon, label, value, color):
    col.markdown(f"""
    <div class="metric-card">
        <div style="font-size:1.6rem">{icon}</div>
        <div class="metric-value" style="color:{color}">{value}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)

kpi(c1, "📦", "Total Transactions", f"{total:,}",       COLORS["blue"])
kpi(c2, "🚨", "Fraud Cases",        f"{fraud_count:,}", COLORS["red"])
kpi(c3, "✅", "Legitimate",          f"{legit_count:,}", COLORS["green"])
kpi(c4, "📊", "Fraud Rate",         f"{fraud_rate:.2f}%", COLORS["amber"])
kpi(c5, "💸", "Avg Fraud Amount",   f"${avg_fraud_amt:,.0f}", COLORS["purple"])

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LIVE PREDICTION RESULT
# ─────────────────────────────────────────────────────────────────────────────
if predict_btn:
    loc_enc = le_loc.transform([pred_location])[0]
    dev_enc = le_dev.transform([pred_device])[0]
    X_pred  = [[pred_amount, loc_enc, dev_enc, pred_hour]]

    prob      = float(log_model.predict_proba(X_pred)[0][1])
    risk      = float(lin_model.predict(X_pred)[0])
    rf_pred   = int(rf_model.predict(X_pred)[0])
    is_fraud  = rf_pred == 1

    insert_transaction({
        "amount": pred_amount, "location": pred_location,
        "device": pred_device, "hour": pred_hour,
        "fraud_prob": round(prob, 4), "risk_score": round(risk, 4),
        "rf_prediction": rf_pred,
    })

    badge = '<span class="fraud-badge">🚨 FRAUD DETECTED</span>' if is_fraud \
            else '<span class="legit-badge">✅ LEGITIMATE</span>'

    st.markdown(f"""
    <div class="predict-box">
        <h3>🔬 Prediction Result &nbsp; {badge}</h3>
        <div style="display:flex; gap:40px; margin-top:12px">
            <div><b>Fraud Probability</b><br>
                 <span style="font-size:1.8rem;color:{'#ef4444' if prob>0.5 else '#22c55e'}">
                 {prob*100:.1f}%</span></div>
            <div><b>Risk Score</b><br>
                 <span style="font-size:1.8rem;color:{COLORS['amber']}">{risk:.3f}</span></div>
            <div><b>Amount</b><br>
                 <span style="font-size:1.8rem">${pred_amount:,}</span></div>
            <div><b>Location / Device</b><br>
                 <span style="font-size:1.8rem">{pred_location} / {pred_device}</span></div>
            <div><b>Hour</b><br>
                 <span style="font-size:1.8rem">{pred_hour:02d}:00</span></div>
        </div>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Analytics Dashboard",
    "📈 Overview",
    "⏱️ Time Analysis",
    "🌍 Location & Device",
    "🔥 Heatmaps",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – ANALYTICS DASHBOARD (summary)
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_l, col_r = st.columns(2)

    # Pie – fraud split
    with col_l:
        pie_df = pd.DataFrame({
            "Type": ["Fraud", "Legitimate"],
            "Count": [fraud_count, legit_count]
        })
        fig_pie = px.pie(
            pie_df, names="Type", values="Count",
            color="Type",
            color_discrete_map={"Fraud": COLORS["red"], "Legitimate": COLORS["green"]},
            hole=0.55,
        )
        fig_pie.update_traces(textinfo="percent+label", textfont_size=13)
        apply_layout(fig_pie, "Fraud vs Legitimate Split")
        st.plotly_chart(fig_pie, use_container_width=True)

    # Amount histogram
    with col_r:
        fig_hist = px.histogram(
            fdf, x="amount", nbins=50, color="is_fraud",
            color_discrete_map={0: COLORS["green"], 1: COLORS["red"]},
            barmode="overlay", opacity=0.75,
            labels={"is_fraud": "Fraud"},
        )
        apply_layout(fig_hist, "Transaction Amount Distribution")
        st.plotly_chart(fig_hist, use_container_width=True)

    # Daily trend
    daily = fdf.groupby("day").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    ).reset_index()
    daily["rate"] = daily.fraud / daily.total * 100

    fig_daily = go.Figure()
    fig_daily.add_trace(go.Scatter(
        x=daily.day, y=daily.fraud,
        mode="lines+markers",
        name="Fraud Cases",
        line=dict(color=COLORS["red"], width=2),
        fill="tozeroy",
        fillcolor=COLORS["red_fill"],
    ))
    fig_daily.add_trace(go.Scatter(
        x=daily.day, y=daily.total,
        mode="lines",
        name="Total",
        line=dict(color=COLORS["blue"], width=1.5, dash="dot"),
    ))
    apply_layout(fig_daily, "Daily Transaction & Fraud Trend")
    st.plotly_chart(fig_daily, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    # Fraud rate by amount bucket
    fdf2 = fdf.copy()
    bins  = [0, 1000, 2500, 5000, 7500, 10000]
    labels = ["$0-1k", "$1k-2.5k", "$2.5k-5k", "$5k-7.5k", "$7.5k-10k"]
    fdf2["amount_bucket"] = pd.cut(fdf2.amount, bins=bins, labels=labels)

    bucket_stats = fdf2.groupby("amount_bucket", observed=True).agg(
        fraud_rate=("is_fraud", "mean"),
        count=("is_fraud", "count"),
    ).reset_index()
    bucket_stats["fraud_pct"] = bucket_stats.fraud_rate * 100

    fig_bucket = px.bar(
        bucket_stats,
        x="amount_bucket", y="fraud_pct",
        text=bucket_stats.fraud_pct.map(lambda x: f"{x:.1f}%"),
        color="fraud_pct",
        color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
        labels={"fraud_pct": "Fraud Rate (%)", "amount_bucket": "Amount Range"},
    )
    fig_bucket.update_traces(textposition="outside")
    apply_layout(fig_bucket, "Fraud Rate by Transaction Amount Bucket")
    st.plotly_chart(fig_bucket, use_container_width=True)

    col1, col2 = st.columns(2)

    # Box plot amount vs fraud
    with col1:
        fig_box = px.box(
            fdf, x="is_fraud", y="amount",
            color="is_fraud",
            color_discrete_map={0: COLORS["green"], 1: COLORS["red"]},
            labels={"is_fraud": "Is Fraud", "amount": "Amount ($)"},
        )
        apply_layout(fig_box, "Amount Distribution: Fraud vs Legit")
        st.plotly_chart(fig_box, use_container_width=True)

    with col2:
        # Fraud rate by device
        dev_stats = fdf.groupby("device").agg(
            fraud_rate=("is_fraud", "mean"),
            count=("is_fraud", "count"),
        ).reset_index()
        dev_stats["fraud_pct"] = dev_stats.fraud_rate * 100

        fig_dev_rate = px.bar(
            dev_stats, x="device", y="fraud_pct",
            color="device",
            color_discrete_sequence=[COLORS["blue"], COLORS["purple"]],
            text=dev_stats.fraud_pct.map(lambda x: f"{x:.2f}%"),
            labels={"fraud_pct": "Fraud Rate (%)", "device": "Device"},
        )
        fig_dev_rate.update_traces(textposition="outside")
        apply_layout(fig_dev_rate, "Fraud Rate by Device Type")
        st.plotly_chart(fig_dev_rate, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – TIME ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    hourly = fdf.groupby("hour").agg(
        fraud=("is_fraud", "sum"),
        total=("is_fraud", "count"),
    ).reset_index()
    hourly["rate"] = hourly.fraud / hourly.total * 100

    # Fraud count by hour
    fig_hr_count = go.Figure()
    fig_hr_count.add_trace(go.Bar(
        x=hourly.hour, y=hourly.fraud,
        marker_color=COLORS["red"],
        name="Fraud Cases",
        opacity=0.85,
    ))
    fig_hr_count.add_trace(go.Scatter(
        x=hourly.hour, y=hourly.rate,
        mode="lines+markers",
        name="Fraud Rate %",
        yaxis="y2",
        line=dict(color=COLORS["amber"], width=2),
    ))
    fig_hr_count.update_layout(
        yaxis2=dict(overlaying="y", side="right", title="Fraud Rate %",
                    gridcolor=COLORS["border"], color=COLORS["amber"]),
        **CHART_LAYOUT,
        title="Fraud by Hour of Day",
        barmode="overlay",
    )
    st.plotly_chart(fig_hr_count, use_container_width=True)

    # Fraud rate area chart
    fig_rate_hour = go.Figure()
    fig_rate_hour.add_trace(go.Scatter(
        x=hourly.hour,
        y=hourly.rate,
        mode="lines",
        fill="tozeroy",
        fillcolor=COLORS["amber_fill"],   # ✅ rgba() – no 8-digit hex
        line=dict(color=COLORS["amber"], width=2),
        name="Fraud Rate %",
    ))
    apply_layout(fig_rate_hour, "Fraud Rate (%) Across 24 Hours")
    st.plotly_chart(fig_rate_hour, use_container_width=True)

    # Polar / radar of fraud by hour
    fig_polar = px.line_polar(
        hourly, r="fraud", theta="hour",
        line_close=True,
        color_discrete_sequence=[COLORS["red"]],
    )
    fig_polar.update_traces(fill="toself", fillcolor=COLORS["red_fill"])
    apply_layout(fig_polar, "Fraud Radar – Hour of Day")
    st.plotly_chart(fig_polar, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – LOCATION & DEVICE
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    col1, col2 = st.columns(2)

    loc_stats = fdf.groupby("location").agg(
        fraud=("is_fraud", "sum"),
        total=("is_fraud", "count"),
    ).reset_index()
    loc_stats["rate"] = loc_stats.fraud / loc_stats.total * 100

    with col1:
        fig_loc_bar = px.bar(
            loc_stats.sort_values("fraud", ascending=True),
            x="fraud", y="location", orientation="h",
            color="rate",
            color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
            text=loc_stats.sort_values("fraud", ascending=True).fraud,
            labels={"fraud": "Fraud Cases", "location": "City", "rate": "Rate %"},
        )
        fig_loc_bar.update_traces(textposition="outside")
        apply_layout(fig_loc_bar, "Fraud Cases by City")
        st.plotly_chart(fig_loc_bar, use_container_width=True)

    with col2:
        dev_stats = fdf.groupby("device").agg(
            fraud=("is_fraud", "sum"),
            legitimate=("is_fraud", lambda x: (x == 0).sum()),
        ).reset_index()
        dev_melt = dev_stats.melt(id_vars="device", value_vars=["fraud", "legitimate"])

        fig_dev = px.bar(
            dev_melt, x="device", y="value", color="variable",
            barmode="group",
            color_discrete_map={"fraud": COLORS["red"], "legitimate": COLORS["green"]},
            labels={"value": "Transactions", "device": "Device", "variable": ""},
        )
        apply_layout(fig_dev, "Fraud vs Legitimate by Device")
        st.plotly_chart(fig_dev, use_container_width=True)

    # Sunburst: location > device > fraud
    sb_df = fdf.groupby(["location", "device", "is_fraud"]).size().reset_index(name="count")
    sb_df["fraud_label"] = sb_df.is_fraud.map({0: "Legitimate", 1: "Fraud"})

    fig_sun = px.sunburst(
        sb_df, path=["location", "device", "fraud_label"], values="count",
        color="fraud_label",
        color_discrete_map={"Fraud": COLORS["red"], "Legitimate": COLORS["green"]},
    )
    apply_layout(fig_sun, "Transaction Breakdown: City → Device → Outcome")
    st.plotly_chart(fig_sun, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 – HEATMAPS
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    # Heatmap 1: location vs hour (fraud count)
    heat1 = fdf[fdf.is_fraud == 1].pivot_table(
        values="is_fraud", index="location", columns="hour", aggfunc="count", fill_value=0
    )
    fig_h1 = px.imshow(
        heat1,
        color_continuous_scale=["#0f172a", "#7f1d1d", "#ef4444"],
        labels={"x": "Hour of Day", "y": "City", "color": "Fraud Cases"},
        aspect="auto",
    )
    apply_layout(fig_h1, "🔥 Fraud Heatmap: City × Hour")
    st.plotly_chart(fig_h1, use_container_width=True)

    # Heatmap 2: device vs hour (fraud rate)
    heat2 = fdf.groupby(["device", "hour"]).agg(
        fraud=("is_fraud", "sum"), total=("is_fraud", "count")
    ).reset_index()
    heat2["rate"] = heat2.fraud / heat2.total * 100
    heat2_pivot = heat2.pivot(index="device", columns="hour", values="rate")

    fig_h2 = px.imshow(
        heat2_pivot,
        color_continuous_scale=["#0f172a", "#1e3a5f", "#3b82f6"],
        labels={"x": "Hour of Day", "y": "Device", "color": "Fraud Rate %"},
        aspect="auto",
        text_auto=".1f",
    )
    apply_layout(fig_h2, "📱 Fraud Rate Heatmap: Device × Hour")
    st.plotly_chart(fig_h2, use_container_width=True)

    # Heatmap 3: location vs day (fraud)
    heat3 = fdf[fdf.is_fraud == 1].pivot_table(
        values="is_fraud", index="location", columns="day", aggfunc="count", fill_value=0
    )
    fig_h3 = px.imshow(
        heat3,
        color_continuous_scale=["#0f172a", "#4a1d96", "#8b5cf6"],
        labels={"x": "Day of Month", "y": "City", "color": "Fraud Cases"},
        aspect="auto",
    )
    apply_layout(fig_h3, "📅 Fraud Heatmap: City × Day of Month")
    st.plotly_chart(fig_h3, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TRANSACTION TABLE (separate section below tabs)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📋 Transaction Records")

col_a, col_b = st.columns([3, 1])
with col_a:
    search_q = st.text_input("Search location…", "")
with col_b:
    show_fraud_only = st.checkbox("Fraud only", value=False)

display_df = fdf.copy()
if search_q:
    display_df = display_df[display_df.location.str.contains(search_q, case=False)]
if show_fraud_only:
    display_df = display_df[display_df.is_fraud == 1]

st.dataframe(
    display_df[["transaction_id", "amount", "location", "device", "hour", "day", "is_fraud"]]
    .rename(columns={"transaction_id": "ID", "is_fraud": "Fraud"})
    .head(500),
    use_container_width=True,
    height=320,
)

st.download_button(
    "⬇️ Download Filtered CSV",
    data=display_df.to_csv(index=False),
    file_name="fraud_filtered.csv",
    mime="text/csv",
    use_container_width=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION HISTORY
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 🗂️ Live Prediction History")

history = fetch_all_transactions()
if not history.empty:
    history["rf_prediction"] = history["rf_prediction"].map({0: "✅ Legit", 1: "🚨 Fraud"})
    st.dataframe(history.head(50), use_container_width=True, height=260)
else:
    st.info("No predictions yet – use the sidebar predictor to analyze a transaction.")