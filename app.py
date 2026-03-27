"""Book DNA Analytics Dashboard - Home Page"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils import (load_data, load_uploaded, get_clean, CLUSTER_COLORS,
                   PALETTE, CITY_LABELS, PAY_LABELS, PRODUCT_COLS, PRODUCT_NAMES)

st.set_page_config(page_title="Book DNA Analytics", page_icon="📚", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stSidebar"] {background:#1a1612;}
[data-testid="stSidebar"] * {color:#faf8f4 !important;}
.kpi-wrap {background:#faf8f4;border:1px solid #ddd8ce;border-radius:12px;
           padding:18px 20px;text-align:center;}
.kpi-val  {font-size:1.9rem;font-weight:700;color:#1a1612;}
.kpi-lbl  {font-size:0.72rem;color:#7a736b;text-transform:uppercase;letter-spacing:.07em;margin-top:5px;}
.kpi-d    {font-size:0.80rem;font-weight:600;color:#1a6b5a;margin-top:3px;}
.insight  {background:#f3f0ea;border-left:4px solid #c8922a;border-radius:0 8px 8px 0;
           padding:13px 17px;font-size:.88rem;color:#4a4540;line-height:1.7;margin:8px 0;}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 📚 Book DNA")
    st.markdown("*Founder Analytics Dashboard*")
    st.divider()
    st.markdown("**Pages**")
    st.page_link("app.py",                         label="🏠  Home")
    st.page_link("pages/1_Descriptive.py",          label="📊  Descriptive Analysis")
    st.page_link("pages/2_Clustering.py",           label="🔵  Clustering & Personas")
    st.page_link("pages/3_ARM.py",                  label="🔗  Association Rules")
    st.page_link("pages/4_Predictive.py",           label="🔮  Predictive Models")
    st.page_link("pages/5_Prescriptive_Upload.py",  label="🎯  Prescriptive & Upload")
    st.divider()
    up = st.file_uploader("📂 Upload survey CSV", type=["csv"], key="sidebar_upload")
    if up:
        st.session_state["uploaded_file"] = up
        st.success("File loaded!")
    st.divider()
    st.caption("Book DNA v2.0 · Streamlit")

# Load data - use session_state to cache across reruns
if "df" not in st.session_state:
    st.session_state["df"] = load_data()
if "uploaded_file" in st.session_state and "df_uploaded" not in st.session_state:
    st.session_state["df_uploaded"] = load_uploaded(st.session_state["uploaded_file"])

df    = st.session_state.get("df_uploaded", st.session_state["df"])
clean = get_clean(df)

st.markdown("# 📚 Book DNA — Founder Analytics Dashboard")
st.markdown("**Descriptive · Diagnostic · Predictive · Prescriptive** analysis for data-driven decision making")
st.markdown("---")

# KPI ROW
will_buy_pct = clean["will_buy"].mean() * 100
avg_spend    = clean["max_single_spend"].mean()
avg_nps      = clean["nps_proxy"].mean()
promoters    = (clean["nps_proxy"] >= 9).mean() * 100
top_seg      = clean["dna_segment"].value_counts().idxmax()
psm_med      = clean["psm_bargain"].median()
churn_n      = int(((clean["switching_tendency"] >= 3) & (clean["nps_proxy"] <= 5)).sum())

cols = st.columns(7)
kpis = [
    (f"{len(df):,}",          "Total respondents",     f"{len(clean):,} clean rows"),
    (f"{will_buy_pct:.1f}%",  "Will buy",              "purchase intent"),
    (f"Rs{avg_spend:,.0f}",   "Avg max spend",         "per purchase"),
    (f"{avg_nps:.1f}/10",    "NPS proxy avg",         f"{promoters:.0f}% promoters"),
    (top_seg.split()[0],      "Largest persona",       f"{clean['dna_segment'].value_counts().max()} people"),
    (f"Rs{psm_med:,.0f}",    "Optimal box price",     "PSM median"),
    (f"{churn_n}",            "Churn-risk users",      "switching>=3 & NPS<=5"),
]
for col, (val, lbl, delta) in zip(cols, kpis):
    with col:
        st.markdown(f"""<div class="kpi-wrap">
        <div class="kpi-val">{val}</div>
        <div class="kpi-lbl">{lbl}</div>
        <div class="kpi-d">{delta}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")
left, right = st.columns([1.2, 1])

with left:
    st.subheader("Respondent distribution by DNA segment")
    seg_df = clean["dna_segment"].value_counts().reset_index()
    seg_df.columns = ["Segment","Count"]
    seg_df["Pct"] = (seg_df["Count"] / len(clean) * 100).round(1)
    fig = go.Figure(go.Bar(
        x=seg_df["Segment"], y=seg_df["Count"],
        marker_color=[CLUSTER_COLORS.get(s,"#888") for s in seg_df["Segment"]],
        text=seg_df["Pct"].astype(str)+"%", textposition="outside",
    ))
    fig.update_layout(height=320, margin=dict(t=20,b=10), xaxis_title=None,
                      yaxis=dict(title="Respondents",showgrid=True,gridcolor="#eee"),
                      plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Segment quick stats")
    for _, row in seg_df.iterrows():
        seg   = row["Segment"]
        sub   = clean[clean["dna_segment"] == seg]
        buy   = sub["will_buy"].mean() * 100
        spend = sub["max_single_spend"].mean()
        color = CLUSTER_COLORS.get(seg,"#888")
        st.markdown(f"""<div style="border-left:4px solid {color};background:#faf8f4;
             border-radius:0 8px 8px 0;padding:10px 14px;margin-bottom:6px;">
            <strong style="color:{color}">{seg}</strong> &nbsp;·&nbsp;
            n={row['Count']} ({row['Pct']}%) &nbsp;·&nbsp;
            Buy: <strong>{buy:.0f}%</strong> &nbsp;·&nbsp;
            Spend: <strong>Rs{spend:,.0f}</strong></div>""", unsafe_allow_html=True)

st.markdown("---")
st.subheader("Purchase intent rate by segment")
buy_seg = clean.groupby("dna_segment")["will_buy"].mean().reset_index()
buy_seg["Buy %"] = (buy_seg["will_buy"] * 100).round(1)
buy_seg = buy_seg.sort_values("Buy %", ascending=False)
fig2 = go.Figure(go.Bar(
    x=buy_seg["dna_segment"], y=buy_seg["Buy %"],
    marker_color=[CLUSTER_COLORS.get(s,"#888") for s in buy_seg["dna_segment"]],
    text=buy_seg["Buy %"].astype(str)+"%", textposition="outside",
))
fig2.update_layout(height=300, xaxis_title=None,
                   yaxis=dict(title="% Will Buy",range=[0,100],showgrid=True,gridcolor="#eee"),
                   plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=10,b=10))
st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.subheader("📌 Key founder insights")
ic1, ic2, ic3 = st.columns(3)
with ic1:
    prod = [(n, clean[c].mean()*100) for c,n in zip(PRODUCT_COLS, PRODUCT_NAMES) if c in clean.columns]
    prod.sort(key=lambda x: -x[1])
    lines = "<br>".join([f"• {n}: {v:.0f}%" for n,v in prod[:5]])
    st.markdown(f'<div class="insight"><strong>Product demand rank</strong><br>{lines}</div>',
                unsafe_allow_html=True)
with ic2:
    cb = clean.groupby("city_tier")["will_buy"].mean()*100
    bc = CITY_LABELS.get(cb.idxmax(), str(cb.idxmax()))
    t12 = (clean["city_tier"]<=2).mean()*100
    st.markdown(f"""<div class="insight"><strong>Geographic priority</strong><br>
    Highest buy intent: <strong>{bc} ({cb.max():.0f}%)</strong><br>
    Metro+Tier1 = {t12:.0f}% of high-intent respondents<br>
    Tier 2 blocked mainly by delivery friction</div>""", unsafe_allow_html=True)
with ic3:
    upi = (clean["payment_method"]==1).mean()*100
    cc  = (clean["payment_method"]==3).mean()*100
    st.markdown(f"""<div class="insight"><strong>Payment & pricing</strong><br>
    UPI dominant: <strong>{upi:.0f}%</strong><br>
    Credit card: <strong>{cc:.0f}%</strong> (highest spenders)<br>
    PSM optimal price: Rs{int(psm_med)}</div>""", unsafe_allow_html=True)
