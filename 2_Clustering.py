"""Page 2 - Clustering & Personas"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils import (load_data, get_clean, run_kmeans, compute_elbow_silhouette,
                   compute_pca, get_cluster_segment_map,
                   CLUSTER_COLORS, PALETTE, PRODUCT_COLS, PRODUCT_NAMES)

st.set_page_config(page_title="Clustering - Book DNA", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"]{background:#1a1612;}
[data-testid="stSidebar"] *{color:#faf8f4 !important;}
.insight{background:#f3f0ea;border-left:4px solid #c8922a;border-radius:0 8px 8px 0;
         padding:13px 17px;font-size:.88rem;color:#4a4540;line-height:1.7;margin:8px 0;}
</style>""", unsafe_allow_html=True)

if "df" not in st.session_state:
    st.session_state["df"] = load_data()
df    = st.session_state.get("df_uploaded", st.session_state["df"])
clean = get_clean(df)

st.title("🔵 Clustering & Customer Personas")
st.markdown("---")

# 1. ELBOW + SILHOUETTE
st.subheader("1. Finding the optimal number of clusters")
k_max = st.slider("Explore k up to:", 4, 12, 9)

with st.spinner("Computing Elbow and Silhouette scores..."):
    ks, inertias, sils = compute_elbow_silhouette(clean, k_max=k_max)

best_k = ks[int(np.argmax(sils))]
col_el, col_si = st.columns(2)

with col_el:
    fig_el = go.Figure()
    fig_el.add_trace(go.Scatter(x=ks, y=inertias, mode="lines+markers",
                                 line=dict(color="#5C3D8F",width=2.5),
                                 marker=dict(size=8,color="#5C3D8F")))
    fig_el.add_vline(x=5, line_dash="dash", line_color="#C8922A", line_width=2,
                      annotation_text="Optimal k=5", annotation_position="top right")
    fig_el.update_layout(title="Elbow Chart - Inertia vs k",
                          xaxis=dict(title="k",dtick=1,showgrid=True,gridcolor="#eee"),
                          yaxis=dict(title="Inertia",showgrid=True,gridcolor="#eee"),
                          height=360, plot_bgcolor="white", paper_bgcolor="white",
                          margin=dict(t=50,b=20))
    st.plotly_chart(fig_el, use_container_width=True)

with col_si:
    bar_c = ["#C8922A" if k==5 else "#5C3D8F" for k in ks]
    fig_si = go.Figure(go.Bar(x=ks, y=sils, marker_color=bar_c,
                               text=[f"{s:.3f}" for s in sils], textposition="outside"))
    fig_si.add_hline(y=max(sils), line_dash="dot", line_color="#1A6B5A",
                      annotation_text=f"Best: {max(sils):.3f} at k={best_k}")
    fig_si.update_layout(title="Silhouette Score vs k (higher = better)",
                          xaxis=dict(title="k",dtick=1,showgrid=True,gridcolor="#eee"),
                          yaxis=dict(title="Silhouette",showgrid=True,gridcolor="#eee",
                                     range=[0,max(sils)*1.28]),
                          height=360, plot_bgcolor="white", paper_bgcolor="white",
                          margin=dict(t=50,b=20))
    st.plotly_chart(fig_si, use_container_width=True)

st.markdown(f'<div class="insight"><strong>Clustering validation:</strong> Elbow bends at k=5. Silhouette peaks at k={best_k} (score={max(sils):.3f}). 5 clusters map to 5 Book DNA personas.</div>',
            unsafe_allow_html=True)

# 2. TRAIN K=5
st.markdown("---")
st.subheader("2. K-Means (k=5) — cluster results")

if "km_results" not in st.session_state:
    with st.spinner("Training K-Means..."):
        km, sc, labels, feats = run_kmeans(clean, k=5)
        cmap = get_cluster_segment_map(clean, labels)
        pca_df, ev = compute_pca(clean, labels)
        pca_df["persona"] = pca_df["cluster"].map(cmap)
        st.session_state["km_results"] = (km, sc, labels, feats, cmap, pca_df, ev)

km, sc, labels, feats, cmap, pca_df, ev = st.session_state["km_results"]
clean_c = clean.copy()
clean_c["persona"] = [cmap.get(int(l), f"C{l}") for l in labels]

col_pca, col_sz = st.columns([2.2, 1])
with col_pca:
    fig_pca = px.scatter(pca_df, x="PC1", y="PC2", color="persona",
                          color_discrete_map=CLUSTER_COLORS, opacity=0.62, height=400,
                          title=f"PCA 2-D view (PC1={ev[0]:.1%} · PC2={ev[1]:.1%})")
    fig_pca.update_traces(marker=dict(size=5))
    fig_pca.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                           legend=dict(title="Persona"), margin=dict(t=55,b=10),
                           xaxis=dict(showgrid=True,gridcolor="#eee"),
                           yaxis=dict(showgrid=True,gridcolor="#eee"))
    st.plotly_chart(fig_pca, use_container_width=True)
with col_sz:
    st.markdown("**Cluster sizes**")
    for c in sorted(cmap.keys()):
        seg   = cmap[c]
        cnt   = int((labels==c).sum())
        pct   = cnt/len(labels)*100
        color = CLUSTER_COLORS.get(seg,"#888")
        st.markdown(f"""<div style="border-left:4px solid {color};background:#faf8f4;
             border-radius:0 8px 8px 0;padding:10px 14px;margin-bottom:6px;">
            <strong style="color:{color};font-size:.88rem">{seg}</strong><br>
            <span style="color:#7a736b;font-size:.82rem">n={cnt} ({pct:.1f}%)</span>
        </div>""", unsafe_allow_html=True)

# 3. PERSONA TABS
st.markdown("---")
st.subheader("3. Persona deep-dive")
seg_order = list(CLUSTER_COLORS.keys())
tabs = st.tabs(seg_order)

for tab, seg in zip(tabs, seg_order):
    with tab:
        sub = clean[clean["dna_segment"]==seg]
        if len(sub)==0:
            st.info("No data."); continue
        k1,k2,k3,k4,k5 = st.columns(5)
        k1.metric("Count",       f"{len(sub)}")
        k2.metric("Will buy",    f"{sub['will_buy'].mean()*100:.0f}%")
        k3.metric("Avg spend",   f"Rs{sub['max_single_spend'].mean():,.0f}")
        k4.metric("NPS proxy",   f"{sub['nps_proxy'].mean():.1f}/10")
        k5.metric("Stress",      f"{sub['stress_score'].mean():.1f}/16")
        la, ra = st.columns(2)
        with la:
            traits = ["openness_score","conscientiousness_score","extraversion_score",
                      "agreeableness_score","neuroticism_score"]
            tlbls  = ["Openness","Conscient.","Extraversion","Agreeableness","Neuroticism"]
            means  = [sub[t].mean() if t in sub.columns else 3 for t in traits]
            mc = means+[means[0]]; lc = tlbls+[tlbls[0]]
            color = CLUSTER_COLORS.get(seg,"#5C3D8F")
            fig_r = go.Figure(go.Scatterpolar(r=mc, theta=lc, fill="toself",
                                               line_color=color, fillcolor=color+"30"))
            fig_r.update_layout(polar=dict(radialaxis=dict(visible=True,range=[1,5])),
                                 title="OCEAN profile", height=310,
                                 margin=dict(t=55,b=10), showlegend=False,
                                 paper_bgcolor="white")
            st.plotly_chart(fig_r, use_container_width=True)
        with ra:
            pp_data = [(PRODUCT_NAMES[PRODUCT_COLS.index(c)], sub[c].mean()*100)
                       for c in PRODUCT_COLS if c in sub.columns]
            pp_df = pd.DataFrame(pp_data, columns=["Product","Pct"]).sort_values("Pct",ascending=True)
            fig_p = go.Figure(go.Bar(y=pp_df["Product"], x=pp_df["Pct"], orientation="h",
                                      marker_color=CLUSTER_COLORS.get(seg,"#888"),
                                      text=[f"{v:.0f}%" for v in pp_df["Pct"]],
                                      textposition="outside"))
            fig_p.update_layout(title="Product interest (%)", height=310,
                                 margin=dict(t=55,b=10,r=60),
                                 xaxis=dict(range=[0,102],showgrid=True,gridcolor="#eee"),
                                 yaxis_title=None, plot_bgcolor="white",paper_bgcolor="white")
            st.plotly_chart(fig_p, use_container_width=True)
        s1,s2,s3,s4 = st.columns(4)
        s1.metric("Books/month",   f"{sub['books_per_month'].mean():.1f}")
        s2.metric("PSM bargain",   f"Rs{sub['psm_bargain'].median():,.0f}")
        s3.metric("Churn risk",    f"{sub['switching_tendency'].mean():.1f}/4")
        s4.metric("Sharing level", f"{sub['social_sharing_level'].mean():.1f}/4")

st.markdown('<div class="insight"><strong>Strategy:</strong> Midnight Escapist (30%) = primary. Curious Explorer (18%) = growth engine. Non-Reader (12%) = deprioritize paid spend.</div>',
            unsafe_allow_html=True)
