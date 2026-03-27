"""Page 5 - Prescriptive Analysis + Upload & Predict"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils import (load_data, load_uploaded, get_clean,
                   train_classifiers, train_regressors, run_kmeans,
                   get_cluster_segment_map,
                   CLUSTER_COLORS, PRESCRIPTIVE, PRODUCT_COLS, PRODUCT_NAMES,
                   CLF_FEATURES, REG_FEATURES, CLUSTER_FEATURES,
                   PAY_LABELS, CITY_LABELS, DISCOUNT_LABELS)

st.set_page_config(page_title="Prescriptive - Book DNA", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"]{background:#1a1612;}
[data-testid="stSidebar"] *{color:#faf8f4 !important;}
.pcard{background:#faf8f4;border:1px solid #ddd8ce;border-radius:12px;
       padding:16px 18px;margin-bottom:8px;}
.insight{background:#f3f0ea;border-left:4px solid #c8922a;border-radius:0 8px 8px 0;
         padding:13px 17px;font-size:.88rem;color:#4a4540;line-height:1.7;margin:8px 0;}
</style>""", unsafe_allow_html=True)

if "df" not in st.session_state:
    st.session_state["df"] = load_data()
df    = st.session_state.get("df_uploaded", st.session_state["df"])
clean = get_clean(df)

st.title("Prescriptive Analysis & New Customer Prediction")
st.markdown("---")

tab1,tab2,tab3 = st.tabs(["Prescriptive Strategy","Focus Customer","Upload & Predict"])

# ── TAB 1: PRESCRIPTIVE STRATEGY ─────────────────────────────────────
with tab1:
    st.subheader("Segment-by-segment prescriptive recommendations")

    st.markdown("#### Marketing priority matrix")
    rows_p = []
    for seg in CLUSTER_COLORS:
        sub = clean[clean["dna_segment"]==seg]
        p   = PRESCRIPTIVE[seg]
        rows_p.append({
            "Segment":seg, "Size":len(sub),
            "Buy %":f"{sub['will_buy'].mean()*100:.0f}%",
            "Avg spend":f"Rs{sub['max_single_spend'].mean():,.0f}",
            "Avg NPS":f"{sub['nps_proxy'].mean():.1f}",
            "Churn risk":f"{sub['switching_tendency'].mean():.1f}/4",
            "Priority":p["priority"], "LTV band":p["ltv_band"],
        })
    st.dataframe(pd.DataFrame(rows_p).set_index("Segment"), use_container_width=True)

    st.markdown("---")
    st.markdown("#### Prescriptive action cards")
    for seg,color in CLUSTER_COLORS.items():
        p = PRESCRIPTIVE[seg]
        with st.expander(f"{p['priority']}  {seg}", expanded=(seg=="Midnight Escapist")):
            cx1,cx2,cx3 = st.columns(3)
            with cx1:
                st.markdown(f'<div class="pcard" style="border-top:3px solid {color}"><strong style="color:{color}">Offer</strong><br>{p["offer"]}<br><br><strong style="color:{color}">LTV</strong><br>{p["ltv_band"]}</div>',
                            unsafe_allow_html=True)
            with cx2:
                st.markdown(f'<div class="pcard" style="border-top:3px solid {color}"><strong style="color:{color}">Bundle</strong><br>{p["bundle"]}<br><br><strong style="color:{color}">Churn risk</strong><br>{p["churn_risk"]}</div>',
                            unsafe_allow_html=True)
            with cx3:
                st.markdown(f'<div class="pcard" style="border-top:3px solid {color}"><strong style="color:{color}">Channel</strong><br>{p["channel"]}<br><br><strong style="color:{color}">Best timing</strong><br>{p["timing"]}</div>',
                            unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Discount preference by segment")
    segs_d = sorted(clean["dna_segment"].unique())
    disc_data = {}
    for seg in segs_d:
        sub = clean[clean["dna_segment"]==seg]
        vc  = sub["discount_preference"].value_counts(normalize=True)
        disc_data[seg] = {DISCOUNT_LABELS.get(k,str(k)):round(v*100,1) for k,v in vc.items()}
    disc_df = pd.DataFrame(disc_data).fillna(0).T
    fig_disc = px.bar(disc_df.reset_index(), x="index", y=disc_df.columns.tolist(),
                       barmode="group", height=360,
                       color_discrete_sequence=px.colors.qualitative.Pastel,
                       labels={"index":"Segment","value":"% preference","variable":"Offer type"})
    fig_disc.update_layout(xaxis_title=None,
                            yaxis=dict(title="% preference",showgrid=True,gridcolor="#eee"),
                            plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=10,b=10))
    st.plotly_chart(fig_disc, use_container_width=True)

    st.markdown("---")
    st.markdown("#### High churn-risk customers")
    churn = clean[(clean["switching_tendency"]>=3) &
                  (clean["nps_proxy"]<=5) &
                  (clean["will_buy"]==1)]
    st.metric("High churn-risk would-be buyers", len(churn),
              f"{len(churn)/max(len(clean),1)*100:.1f}% of dataset")
    if len(churn)>0:
        cs = churn["dna_segment"].value_counts().reset_index()
        cs.columns=["Segment","Count"]
        fig_ch = go.Figure(go.Bar(
            x=cs["Segment"],y=cs["Count"],
            marker_color=[CLUSTER_COLORS.get(s,"#888") for s in cs["Segment"]],
            text=cs["Count"],textposition="outside",
        ))
        fig_ch.update_layout(height=300,xaxis_title=None,
                              yaxis=dict(title="Count",showgrid=True,gridcolor="#eee"),
                              plot_bgcolor="white",paper_bgcolor="white",margin=dict(t=10,b=10))
        st.plotly_chart(fig_ch, use_container_width=True)
        st.markdown('<div class="insight"><strong>Churn prevention:</strong> Offer locking incentive before they subscribe: annual plan at 30% saving, loyalty bonus, or money-back guarantee.</div>',
                    unsafe_allow_html=True)

# ── TAB 2: FOCUS CUSTOMER ────────────────────────────────────────────
with tab2:
    st.subheader("The Focus Customer — highest-value acquisition target")
    st.caption("Intersection: high purchase intent + high spend + low churn + high sharing")

    focus = clean[
        (clean["purchase_intent"]<=2) &
        (clean["max_single_spend"]>=750) &
        (clean["switching_tendency"]<=2) &
        (clean["social_sharing_level"]<=2) &
        (clean["nps_proxy"]>=7)
    ].copy()

    st.metric("Focus customers", len(focus),
              f"{len(focus)/max(len(clean),1)*100:.1f}% of dataset")

    if len(focus)>0:
        fa2,fb2 = st.columns(2)
        with fa2:
            st.markdown("#### Who they are")
            top_seg_f = focus["dna_segment"].value_counts().idxmax()
            st.markdown(f"""
| Attribute | Focus customer profile |
|---|---|
| **Top segment** | {top_seg_f} |
| **Avg NPS proxy** | {focus['nps_proxy'].mean():.1f}/10 |
| **Avg stress score** | {focus['stress_score'].mean():.1f}/16 |
| **Avg max spend** | Rs{focus['max_single_spend'].mean():,.0f} |
| **Social sharing** | {focus['social_sharing_level'].mean():.1f}/4 |
| **Payment mode** | {PAY_LABELS.get(int(focus['payment_method'].mode()[0]),'UPI')} |
| **City (mode)** | {CITY_LABELS.get(int(focus['city_tier'].mode()[0]),'Metro')} |
            """)
        with fb2:
            fc_segs = focus["dna_segment"].value_counts().reset_index()
            fc_segs.columns=["Segment","Count"]
            fig_fc = go.Figure(go.Bar(
                x=fc_segs["Segment"],y=fc_segs["Count"],
                marker_color=[CLUSTER_COLORS.get(s,"#888") for s in fc_segs["Segment"]],
                text=fc_segs["Count"],textposition="outside",
            ))
            fig_fc.update_layout(title="Focus customers by segment",height=300,
                                  xaxis_title=None,yaxis=dict(showgrid=True,gridcolor="#eee"),
                                  plot_bgcolor="white",paper_bgcolor="white",margin=dict(t=50,b=10))
            st.plotly_chart(fig_fc, use_container_width=True)

        st.markdown("#### What they want to buy")
        pp_fc = [(PRODUCT_NAMES[PRODUCT_COLS.index(c)],focus[c].mean()*100)
                 for c in PRODUCT_COLS if c in focus.columns]
        pp_fc.sort(key=lambda x:-x[1])
        fig_pf = go.Figure(go.Bar(
            x=[x[0] for x in pp_fc],y=[x[1] for x in pp_fc],
            marker_color="#5C3D8F",
            text=[f"{x[1]:.0f}%" for x in pp_fc],textposition="outside",
        ))
        fig_pf.update_layout(height=290,xaxis_title=None,
                              yaxis=dict(title="% interested",range=[0,100],
                                         showgrid=True,gridcolor="#eee"),
                              plot_bgcolor="white",paper_bgcolor="white",margin=dict(t=10,b=10))
        st.plotly_chart(fig_pf, use_container_width=True)

        st.markdown('<div class="insight"><strong>Focus customer playbook:</strong> Put 60-70% of Year 1 paid marketing budget against this profile. They buy willingly, share organically, and do not churn. Acquire via Instagram Reels (late-night) and BookTok. Lead with candle + journal bundle at Rs599.</div>',
                    unsafe_allow_html=True)
    else:
        st.info("No focus customers found with current criteria.")

# ── TAB 3: UPLOAD & PREDICT ──────────────────────────────────────────
with tab3:
    st.subheader("Upload new survey data — predict DNA segment, buy intent & spend")
    st.caption("Upload a CSV with the same columns as the training data. The pipeline auto-predicts for each row.")

    # Template download
    sample_cols = (["respondent_id"] if "respondent_id" in clean.columns else []) + \
                  [c for c in CLF_FEATURES if c in clean.columns] + \
                  [c for c in REG_FEATURES if c in clean.columns and c not in CLF_FEATURES]
    sample_cols = list(dict.fromkeys(sample_cols))
    template_df = clean[sample_cols].head(3).copy()
    st.download_button(
        label="Download template CSV (3 sample rows)",
        data=template_df.to_csv(index=False),
        file_name="book_dna_upload_template.csv", mime="text/csv",
    )
    st.markdown("---")

    new_file = st.file_uploader("Upload your new survey CSV", type=["csv"], key="new_csv")

    if new_file is not None:
        new_df = pd.read_csv(new_file)
        st.success(f"Loaded {len(new_df):,} new respondents · {new_df.shape[1]} columns")
        st.dataframe(new_df.head(3), use_container_width=True)

        with st.spinner("Running prediction pipeline..."):
            # Train models (use session_state cache)
            if "clf_results" not in st.session_state:
                res,f,sc,rf,dt = train_classifiers(clean)
                st.session_state["clf_results"] = (res,f,sc,rf,dt)
            if "reg_results" not in st.session_state:
                rr,rf2,sc2,rfr,rc = train_regressors(clean)
                st.session_state["reg_results"] = (rr,rf2,sc2,rfr,rc)

            clf_res_u,clf_f_u,_,rf_clf_u,_ = st.session_state["clf_results"]
            reg_res_u,reg_f_u,_,rf_reg_u,_ = st.session_state["reg_results"]

            # K-Means
            km_u, sc_u, lbl_u, km_f_u = run_kmeans(clean, k=5)
            cmap_u = get_cluster_segment_map(clean, lbl_u)

            out = new_df.copy()

            # Cluster assignment
            clus_c = [c for c in km_f_u if c in out.columns]
            if len(clus_c)>=5:
                Xc = out[clus_c].fillna(0)
                for mc in km_f_u:
                    if mc not in Xc.columns: Xc[mc]=0
                Xc = Xc[km_f_u]
                from sklearn.preprocessing import StandardScaler
                Xc_s = sc_u.transform(Xc)
                lbl_new = km_u.predict(Xc_s)
                out["predicted_dna_segment"] = [cmap_u.get(int(l),f"C{l}") for l in lbl_new]
            else:
                out["predicted_dna_segment"] = "Insufficient features"

            # Buy intent
            clf_c = [c for c in clf_f_u if c in out.columns]
            if len(clf_c)>=5:
                Xcl = out[clf_c].fillna(0)
                for mc in clf_f_u:
                    if mc not in Xcl.columns: Xcl[mc]=0
                Xcl = Xcl[clf_f_u]
                prob = rf_clf_u.predict_proba(Xcl)[:,1]
                out["buy_probability"] = np.round(prob,4)
                out["buy_prediction"]  = (prob>=0.5).astype(int)
                out["priority_lead"]   = (prob>=0.65).astype(bool)
            else:
                out["buy_probability"]=np.nan; out["buy_prediction"]=np.nan; out["priority_lead"]=False

            # Spend
            reg_c = [c for c in reg_f_u if c in out.columns]
            if len(reg_c)>=4:
                Xrg = out[reg_c].fillna(0)
                for mc in reg_f_u:
                    if mc not in Xrg.columns: Xrg[mc]=0
                Xrg = Xrg[reg_f_u]
                out["predicted_spend"] = np.round(rf_reg_u.predict(Xrg),0).astype(int)
            else:
                out["predicted_spend"]=np.nan

            # Offer + bundle
            def _offer(row):
                s=str(row.get("predicted_dna_segment",""))
                return PRESCRIPTIVE.get(s,{}).get("offer","Standard intro offer")
            def _bundle(row):
                s=str(row.get("predicted_dna_segment",""))
                return PRESCRIPTIVE.get(s,{}).get("bundle","Curated book bundle")
            out["recommended_offer"]  = out.apply(_offer,axis=1)
            out["recommended_bundle"] = out.apply(_bundle,axis=1)

        st.markdown("---")
        st.subheader("Prediction results")
        s1,s2,s3,s4 = st.columns(4)
        s1.metric("New respondents", len(out))
        if out["buy_probability"].notna().any():
            s2.metric("Predicted will buy",   f"{out['buy_prediction'].mean()*100:.1f}%")
            s3.metric("Priority leads (>=65%)", int(out["priority_lead"].sum()))
        if out["predicted_spend"].notna().any():
            s4.metric("Avg predicted spend",  f"Rs{out['predicted_spend'].mean():,.0f}")

        if "predicted_dna_segment" in out.columns:
            sn = out["predicted_dna_segment"].value_counts().reset_index()
            sn.columns=["Segment","Count"]
            fig_sn = go.Figure(go.Bar(
                x=sn["Segment"],y=sn["Count"],
                marker_color=[CLUSTER_COLORS.get(s,"#888") for s in sn["Segment"]],
                text=sn["Count"],textposition="outside",
            ))
            fig_sn.update_layout(title="Predicted DNA segments",height=300,xaxis_title=None,
                                  yaxis=dict(showgrid=True,gridcolor="#eee"),
                                  plot_bgcolor="white",paper_bgcolor="white",margin=dict(t=50,b=10))
            st.plotly_chart(fig_sn, use_container_width=True)

        disp_cols = (["respondent_id"] if "respondent_id" in out.columns else []) + \
                    [c for c in ["predicted_dna_segment","buy_probability","buy_prediction",
                                 "priority_lead","predicted_spend",
                                 "recommended_offer","recommended_bundle"] if c in out.columns]
        st.dataframe(out[disp_cols].head(25), use_container_width=True)

        st.download_button(
            label="Download enriched predictions CSV",
            data=out.to_csv(index=False),
            file_name="book_dna_predictions_enriched.csv", mime="text/csv",
        )
        st.markdown('<div class="insight"><strong>How to use:</strong> Filter priority_lead=True for highest-ROI outreach. Use recommended_offer to personalise each communication. Use predicted_dna_segment to assign respondents to the right content funnel.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown("""<div style="background:#f9f7f3;border:2px dashed #ddd8ce;border-radius:12px;
                    padding:30px;text-align:center;color:#7a736b;">
                    <strong>Drop your new survey CSV here or click Browse files above.</strong><br><br>
                    Download the template above to ensure column compatibility.
                    </div>""", unsafe_allow_html=True)
