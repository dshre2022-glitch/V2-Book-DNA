"""Page 3 - Association Rule Mining"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils import (load_data, get_clean, run_arm,
                   CLUSTER_COLORS, PRODUCT_COLS, PRODUCT_NAMES)

st.set_page_config(page_title="ARM - Book DNA", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"]{background:#1a1612;}
[data-testid="stSidebar"] *{color:#faf8f4 !important;}
.rule-card{background:#faf8f4;border:1px solid #ddd8ce;border-radius:10px;
           padding:12px 16px;margin-bottom:6px;}
.insight{background:#f3f0ea;border-left:4px solid #c8922a;border-radius:0 8px 8px 0;
         padding:13px 17px;font-size:.88rem;color:#4a4540;line-height:1.7;margin:8px 0;}
</style>""", unsafe_allow_html=True)

if "df" not in st.session_state:
    st.session_state["df"] = load_data()
df    = st.session_state.get("df_uploaded", st.session_state["df"])
clean = get_clean(df)

st.title("🔗 Association Rule Mining")
st.caption("Apriori algorithm — discovers which products, behaviours and barriers are chosen together.")
st.markdown("---")

st.subheader("Algorithm parameters")
pc1,pc2,pc3,pc4 = st.columns(4)
min_sup  = pc1.slider("Min Support",    0.04, 0.30, 0.08, 0.01)
min_conf = pc2.slider("Min Confidence", 0.20, 0.90, 0.40, 0.05)
min_lift = pc3.slider("Min Lift",       1.0,  5.0,  1.2,  0.1)
seg_arm  = pc4.selectbox("Segment:",
               ["All segments"] + sorted(clean["dna_segment"].unique().tolist()))

arm_data = clean if seg_arm=="All segments" else clean[clean["dna_segment"]==seg_arm]

with st.spinner("Mining association rules..."):
    try:
        rules = run_arm(arm_data, min_sup, min_conf, min_lift)
    except Exception as e:
        st.error(f"ARM error: {e}")
        rules = pd.DataFrame()

if rules.empty:
    st.warning("No rules found. Try lowering Support or Confidence thresholds.")
    st.stop()

st.success(f"Found **{len(rules)}** rules for: *{seg_arm}*")
st.markdown("---")

k1,k2,k3,k4 = st.columns(4)
k1.metric("Rules found",    len(rules))
k2.metric("Avg confidence", f"{rules['confidence'].mean():.3f}")
k3.metric("Avg lift",       f"{rules['lift'].mean():.3f}")
k4.metric("Max lift",       f"{rules['lift'].max():.3f}")
st.markdown("---")

# 1. SUPPORT x CONFIDENCE SCATTER
st.subheader("1. Support x Confidence scatter (bubble = Lift)")
fig_sc = go.Figure(go.Scatter(
    x=rules["support"], y=rules["confidence"], mode="markers",
    marker=dict(size=rules["lift"]*12, color=rules["lift"],
                colorscale="Purples", showscale=True,
                colorbar=dict(title="Lift",thickness=14),
                opacity=0.72, line=dict(color="white",width=0.6)),
    text=rules["antecedents"]+" -> "+rules["consequents"],
    hovertemplate="<b>%{text}</b><br>Support:%{x:.4f}<br>Confidence:%{y:.4f}<br>Lift:%{marker.color:.4f}<extra></extra>",
))
fig_sc.update_layout(height=440, plot_bgcolor="white", paper_bgcolor="white",
                      xaxis=dict(title="Support",showgrid=True,gridcolor="#eee"),
                      yaxis=dict(title="Confidence",showgrid=True,gridcolor="#eee"),
                      margin=dict(t=20,b=20))
st.plotly_chart(fig_sc, use_container_width=True)

# 2. TOP 15 BY LIFT
st.markdown("---")
st.subheader("2. Top 15 rules by Lift")
top15 = rules.head(15).copy()
top15["rule"]  = top15["antecedents"]+"  ->  "+top15["consequents"]
top15["label"] = (top15["lift"].round(2).astype(str)
                  +" | conf="+top15["confidence"].round(2).astype(str)
                  +" | sup="+top15["support"].round(3).astype(str))
top15 = top15.sort_values("lift", ascending=True)
fig_bar = go.Figure(go.Bar(
    y=top15["rule"], x=top15["lift"], orientation="h",
    marker=dict(color=top15["lift"],colorscale="Purples",showscale=True,
                colorbar=dict(title="Lift",thickness=14)),
    text=top15["label"], textposition="outside",
))
fig_bar.update_layout(height=max(380,len(top15)*30+60),
                       xaxis=dict(title="Lift",showgrid=True,gridcolor="#eee"),
                       yaxis_title=None, plot_bgcolor="white", paper_bgcolor="white",
                       margin=dict(t=10,b=10,l=10,r=200))
st.plotly_chart(fig_bar, use_container_width=True)

# 3. CONFIDENCE vs LIFT
st.markdown("---")
st.subheader("3. Confidence vs Lift")
fig_cl = go.Figure(go.Scatter(
    x=rules["confidence"], y=rules["lift"], mode="markers",
    marker=dict(size=rules["support"]*120, color=rules["support"],
                colorscale="Teal", showscale=True,
                colorbar=dict(title="Support",thickness=14),
                opacity=0.68, line=dict(color="white",width=0.5)),
    text=rules["antecedents"]+" -> "+rules["consequents"],
    hovertemplate="<b>%{text}</b><br>Confidence:%{x:.4f}<br>Lift:%{y:.4f}<extra></extra>",
))
fig_cl.update_layout(height=400, plot_bgcolor="white", paper_bgcolor="white",
                      xaxis=dict(title="Confidence",showgrid=True,gridcolor="#eee"),
                      yaxis=dict(title="Lift",showgrid=True,gridcolor="#eee"),
                      margin=dict(t=20,b=20))
st.plotly_chart(fig_cl, use_container_width=True)

# 4. FULL TABLE
st.markdown("---")
st.subheader("4. Full rules table")
sort_col = st.selectbox("Sort by:", ["lift","confidence","support"])
disp = rules.sort_values(sort_col, ascending=False).reset_index(drop=True)
disp.index = disp.index + 1
st.dataframe(
    disp.style
        .background_gradient(subset=["lift"],       cmap="Purples")
        .background_gradient(subset=["confidence"], cmap="Blues")
        .background_gradient(subset=["support"],    cmap="Greens")
        .format({"support":"{:.4f}","confidence":"{:.4f}","lift":"{:.4f}"}),
    use_container_width=True, height=400,
)

# 5. BUSINESS ACTIONS
st.markdown("---")
st.subheader("5. Business actions from top rules")
for _, row in rules.head(5).iterrows():
    st.markdown(f"""<div class="rule-card">
    <strong>Rule:</strong> <code>{row['antecedents']}</code> &rarr; <code>{row['consequents']}</code><br>
    <strong>Lift: {row['lift']:.2f}</strong> &nbsp;·&nbsp; Confidence: {row['confidence']:.2f} &nbsp;·&nbsp; Support: {row['support']:.3f}<br>
    <strong>Action:</strong> Customers showing <em>{row['antecedents']}</em> are
    <strong>{row['lift']:.1f}x</strong> more likely to also want <em>{row['consequents']}</em>.
    Bundle these together or use one as an upsell trigger. Covers {row['support']*100:.1f}% of respondents.
    </div>""", unsafe_allow_html=True)

# 6. PRODUCT CO-INTEREST HEATMAP
st.markdown("---")
st.subheader("6. Product co-interest heatmap  P(column | row)")
pp_cols = [c for c in PRODUCT_COLS if c in arm_data.columns]
pp_names = [PRODUCT_NAMES[PRODUCT_COLS.index(c)] for c in pp_cols]
n = len(pp_cols)
matrix = np.zeros((n,n))
for i,ci in enumerate(pp_cols):
    for j,cj in enumerate(pp_cols):
        if i!=j:
            mask = arm_data[ci]==1
            matrix[i][j] = arm_data.loc[mask,cj].mean() if mask.sum()>0 else 0.0
fig_hm = go.Figure(go.Heatmap(
    z=matrix, x=pp_names, y=pp_names, colorscale="Purples", zmin=0, zmax=1,
    text=[[f"{v:.2f}" for v in row] for row in matrix],
    texttemplate="%{text}", colorbar=dict(title="P(col|row)",thickness=14),
))
fig_hm.update_layout(height=420, margin=dict(t=20,b=10),
                      xaxis_title=None, yaxis_title=None,
                      plot_bgcolor="white", paper_bgcolor="white")
st.plotly_chart(fig_hm, use_container_width=True)

st.markdown('<div class="insight"><strong>ARM strategy:</strong> Rules with Lift>2.5 are your best bundle pairs. Barrier->discount rules are your personalised offer engine. Instagram+sharing rules identify your organic ambassador pipeline.</div>',
            unsafe_allow_html=True)
