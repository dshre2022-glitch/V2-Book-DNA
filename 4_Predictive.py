"""Page 4 - Predictive Models"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.tree import export_text
from utils import (load_data, get_clean,
                   train_classifiers, train_format_classifier, train_regressors,
                   CLF_FEATURES, REG_FEATURES, CLUSTER_COLORS, FORMAT_CLASS, PAY_LABELS)

st.set_page_config(page_title="Predictive - Book DNA", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"]{background:#1a1612;}
[data-testid="stSidebar"] *{color:#faf8f4 !important;}
.mcard{background:#faf8f4;border:1px solid #ddd8ce;border-radius:10px;
       padding:14px 16px;text-align:center;}
.mval{font-size:1.65rem;font-weight:700;color:#1a1612;}
.mlbl{font-size:.72rem;color:#7a736b;text-transform:uppercase;letter-spacing:.07em;margin-top:5px;}
.insight{background:#f3f0ea;border-left:4px solid #c8922a;border-radius:0 8px 8px 0;
         padding:13px 17px;font-size:.88rem;color:#4a4540;line-height:1.7;margin:8px 0;}
</style>""", unsafe_allow_html=True)

if "df" not in st.session_state:
    st.session_state["df"] = load_data()
df    = st.session_state.get("df_uploaded", st.session_state["df"])
clean = get_clean(df)

st.title("🔮 Predictive Models")
st.markdown("---")

tab1,tab2,tab3,tab4 = st.tabs([
    "🎯 Buy-Intent Classification",
    "📖 Format Classification",
    "💰 Spend Regression",
    "🔬 Live Prediction",
])

# ── TAB 1: BUY INTENT ────────────────────────────────────────────────
with tab1:
    st.subheader("Will the customer buy? — Binary classification")
    st.caption("Target: will_buy (1=Yes, 0=No). Three models compared.")

    if "clf_results" not in st.session_state:
        with st.spinner("Training classifiers..."):
            res, feats, sc, rf_m, dt_m = train_classifiers(clean)
            st.session_state["clf_results"] = (res, feats, sc, rf_m, dt_m)
    clf_res, clf_feats, clf_sc, rf_model, dt_model = st.session_state["clf_results"]

    model_sel = st.selectbox("Inspect model:", list(clf_res.keys()), key="clf_sel")
    r = clf_res[model_sel]

    st.markdown("#### Performance metrics")
    m1,m2,m3,m4,m5 = st.columns(5)
    for col,lbl,val in [
        (m1,"Accuracy",  f"{r['accuracy']*100:.2f}%"),
        (m2,"Precision", f"{r['precision']*100:.2f}%"),
        (m3,"Recall",    f"{r['recall']*100:.2f}%"),
        (m4,"F1-Score",  f"{r['f1']*100:.2f}%"),
        (m5,"ROC-AUC",   f"{r['roc_auc']:.4f}"),
    ]:
        with col:
            st.markdown(f'<div class="mcard"><div class="mval">{val}</div><div class="mlbl">{lbl}</div></div>',
                        unsafe_allow_html=True)

    st.markdown("---")
    col_cm, col_roc = st.columns(2)

    with col_cm:
        st.markdown("#### Confusion matrix")
        cm   = r["cm"]
        lbls = ["Won't buy (0)","Will buy (1)"]
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=lbls, y=lbls,
            colorscale=[[0,"#EEEDFE"],[1,"#5C3D8F"]],
            text=cm, texttemplate="<b>%{text}</b>",
            textfont=dict(size=20), showscale=False,
        ))
        fig_cm.update_layout(height=330, margin=dict(t=20,b=20),
                              xaxis_title="Predicted", yaxis_title="Actual",
                              plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_cm, use_container_width=True)
        tn,fp,fn,tp = cm.ravel()
        st.caption(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")

    with col_roc:
        st.markdown("#### ROC curve — all models")
        roc_colors = {"Random Forest":"#5C3D8F","Logistic Regression":"#C8922A","Decision Tree":"#1A6B5A"}
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                                      line=dict(dash="dash",color="#ccc",width=1.5),
                                      name="Random (AUC=0.50)"))
        for name, ri in clf_res.items():
            fig_roc.add_trace(go.Scatter(
                x=ri["fpr"], y=ri["tpr"], mode="lines",
                line=dict(color=roc_colors.get(name,"#888"),
                           width=3 if name==model_sel else 1.6),
                name=f"{name} (AUC={ri['roc_auc']:.3f})",
            ))
        fig_roc.update_layout(height=330, margin=dict(t=20,b=20),
                               xaxis=dict(title="False Positive Rate",range=[0,1],showgrid=True,gridcolor="#eee"),
                               yaxis=dict(title="True Positive Rate",range=[0,1],showgrid=True,gridcolor="#eee"),
                               legend=dict(x=0.32,y=0.08,font=dict(size=10)),
                               plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Feature importance — Random Forest")
    fi_df = pd.DataFrame({"Feature":clf_feats,"Importance":rf_model.feature_importances_})
    fi_df = fi_df.sort_values("Importance",ascending=True).tail(20)
    fig_fi = go.Figure(go.Bar(
        y=fi_df["Feature"], x=fi_df["Importance"], orientation="h",
        marker=dict(color=fi_df["Importance"],colorscale="Purples",showscale=False),
        text=[f"{v:.4f}" for v in fi_df["Importance"]], textposition="outside",
    ))
    fig_fi.update_layout(height=530, margin=dict(t=10,b=10,l=10,r=90),
                          xaxis=dict(title="Importance",showgrid=True,gridcolor="#eee"),
                          yaxis_title=None, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Decision tree rules (max depth 5)")
    feats_dt = [c for c in CLF_FEATURES if c in clean.columns]
    tree_txt = export_text(dt_model, feature_names=feats_dt, max_depth=5)
    if len(tree_txt) > 4000:
        tree_txt = tree_txt[:4000]+"\n... [truncated]"
    with st.expander("View decision tree"):
        st.code(tree_txt)

    st.markdown("---")
    st.markdown("#### Model comparison")
    comp = [{"Model":n,"Accuracy":f"{ri['accuracy']*100:.2f}%","Precision":f"{ri['precision']*100:.2f}%",
             "Recall":f"{ri['recall']*100:.2f}%","F1-Score":f"{ri['f1']*100:.2f}%",
             "ROC-AUC":f"{ri['roc_auc']:.4f}"} for n,ri in clf_res.items()]
    st.dataframe(pd.DataFrame(comp).set_index("Model"), use_container_width=True)

    st.markdown('<div class="insight"><strong>Classification insight:</strong> Top predictors: nps_proxy, stress_score, personalization_importance, switching_tendency. Stressed customers who would recommend a reading brand are your most reliable buyers.</div>',
                unsafe_allow_html=True)

# ── TAB 2: FORMAT CLASSIFICATION ─────────────────────────────────────
with tab2:
    st.subheader("Format preference — 3-class classification")
    st.caption("Classes: Physical / Mixed / Digital")

    if "fmt_results" not in st.session_state:
        with st.spinner("Training format classifier..."):
            fmt_m, fmt_f, fmt_metrics = train_format_classifier(clean)
            st.session_state["fmt_results"] = (fmt_m, fmt_f, fmt_metrics)
    fmt_model, fmt_feats, fmt_met = st.session_state["fmt_results"]

    f1,f2,f3,f4 = st.columns(4)
    for col,lbl,val in [
        (f1,"Accuracy",         f"{fmt_met['accuracy']*100:.2f}%"),
        (f2,"Precision (wtd.)", f"{fmt_met['precision']*100:.2f}%"),
        (f3,"Recall (wtd.)",    f"{fmt_met['recall']*100:.2f}%"),
        (f4,"F1-Score (wtd.)",  f"{fmt_met['f1']*100:.2f}%"),
    ]:
        with col:
            st.markdown(f'<div class="mcard"><div class="mval">{val}</div><div class="mlbl">{lbl}</div></div>',
                        unsafe_allow_html=True)

    st.markdown("---")
    fa,fb = st.columns(2)
    with fa:
        st.markdown("#### Confusion matrix")
        cm2  = fmt_met["cm"]
        cls2 = fmt_met["classes"]
        fig_cm2 = go.Figure(go.Heatmap(
            z=cm2, x=cls2, y=cls2,
            colorscale=[[0,"#E1F5EE"],[1,"#0F6E56"]],
            text=cm2, texttemplate="<b>%{text}</b>",
            textfont=dict(size=18), showscale=False,
        ))
        fig_cm2.update_layout(height=320, margin=dict(t=20,b=20),
                               xaxis_title="Predicted", yaxis_title="Actual",
                               plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_cm2, use_container_width=True)
    with fb:
        st.markdown("#### Format distribution")
        fd = clean["format_class"].map(FORMAT_CLASS).value_counts().reset_index()
        fd.columns=["Format","Count"]
        fig_fd = go.Figure(go.Pie(labels=fd["Format"],values=fd["Count"],
                                   hole=0.42,marker_colors=["#5C3D8F","#C8922A","#1A6B5A"]))
        fig_fd.update_layout(height=320, margin=dict(t=20,b=20),
                              legend=dict(font=dict(size=11)))
        st.plotly_chart(fig_fd, use_container_width=True)

    st.markdown('<div class="insight"><strong>Format insight:</strong> Physical customers -> print kit promotions. Digital-first -> e-book affiliate links. Mixed-format (largest group) -> ideal subscription box target.</div>',
                unsafe_allow_html=True)

# ── TAB 3: REGRESSION ────────────────────────────────────────────────
with tab3:
    st.subheader("Predicting max single spend (Rs) — Regression")
    st.caption("Target: max_single_spend. Random Forest vs Ridge Regression.")

    if "reg_results" not in st.session_state:
        with st.spinner("Training regressors..."):
            reg_res, reg_feats, reg_sc, rf_reg, reg_coef = train_regressors(clean)
            st.session_state["reg_results"] = (reg_res, reg_feats, reg_sc, rf_reg, reg_coef)
    reg_res, reg_feats, reg_sc, rf_reg, reg_coef = st.session_state["reg_results"]

    reg_sel = st.selectbox("Model:", list(reg_res.keys()), key="reg_sel")
    rr = reg_res[reg_sel]

    r1,r2 = st.columns(2)
    r1.markdown(f'<div class="mcard"><div class="mval">{rr["r2"]:.4f}</div><div class="mlbl">R² Score</div></div>',
                unsafe_allow_html=True)
    r2.markdown(f'<div class="mcard"><div class="mval">Rs{rr["rmse"]:,.0f}</div><div class="mlbl">RMSE</div></div>',
                unsafe_allow_html=True)

    st.markdown("---")
    ra,rb = st.columns(2)
    with ra:
        st.markdown("#### Predicted vs Actual")
        maxv = float(max(rr["y_test"].max(), rr["y_pred"].max()))
        fig_pa = go.Figure()
        fig_pa.add_trace(go.Scatter(x=rr["y_test"],y=rr["y_pred"],mode="markers",
                                     marker=dict(color="#5C3D8F",size=5,opacity=0.48),
                                     name="Predictions"))
        fig_pa.add_trace(go.Scatter(x=[0,maxv],y=[0,maxv],mode="lines",
                                     line=dict(dash="dash",color="#C8922A",width=2),
                                     name="Perfect fit"))
        fig_pa.update_layout(height=380, margin=dict(t=20,b=20),
                              xaxis=dict(title="Actual (Rs)",showgrid=True,gridcolor="#eee"),
                              yaxis=dict(title="Predicted (Rs)",showgrid=True,gridcolor="#eee"),
                              legend=dict(x=0.02,y=0.95),
                              plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_pa, use_container_width=True)
    with rb:
        st.markdown("#### Residual distribution")
        resid = rr["y_test"] - rr["y_pred"]
        fig_res = go.Figure(go.Histogram(x=resid, nbinsx=40,
                                          marker_color="#5C3D8F", opacity=0.78))
        fig_res.add_vline(x=0, line_dash="dash", line_color="#C8922A",
                           line_width=2, annotation_text="Zero residual")
        fig_res.update_layout(height=380, margin=dict(t=20,b=20),
                               xaxis=dict(title="Residual (Actual - Predicted)",
                                          showgrid=True,gridcolor="#eee"),
                               yaxis=dict(title="Count",showgrid=True,gridcolor="#eee"),
                               plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_res, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Feature importance — Random Forest Regressor")
    rfi = pd.DataFrame({"Feature":reg_feats,"Importance":rf_reg.feature_importances_})
    rfi = rfi.sort_values("Importance",ascending=True)
    fig_rfi = go.Figure(go.Bar(
        y=rfi["Feature"],x=rfi["Importance"],orientation="h",
        marker=dict(color=rfi["Importance"],colorscale="Teal",showscale=False),
        text=[f"{v:.4f}" for v in rfi["Importance"]],textposition="outside",
    ))
    fig_rfi.update_layout(height=400,margin=dict(t=10,b=10,l=10,r=90),
                           xaxis=dict(title="Importance",showgrid=True,gridcolor="#eee"),
                           yaxis_title=None,plot_bgcolor="white",paper_bgcolor="white")
    st.plotly_chart(fig_rfi, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Ridge regression — coefficient plot")
    coef_df = pd.DataFrame({"Feature":list(reg_coef.keys()),
                             "Coefficient":list(reg_coef.values())})
    coef_df = coef_df.sort_values("Coefficient",key=abs,ascending=True)
    bar_cols = ["#1A6B5A" if v>=0 else "#D45379" for v in coef_df["Coefficient"]]
    fig_coef = go.Figure(go.Bar(
        y=coef_df["Feature"],x=coef_df["Coefficient"],orientation="h",
        marker_color=bar_cols,
        text=[f"{v:+.1f}" for v in coef_df["Coefficient"]],textposition="outside",
    ))
    fig_coef.add_vline(x=0,line_color="#ccc",line_width=1)
    fig_coef.update_layout(height=400,margin=dict(t=10,b=10,l=10,r=80),
                            xaxis=dict(title="Coefficient (Rs impact)",
                                       showgrid=True,gridcolor="#eee"),
                            yaxis_title=None,plot_bgcolor="white",paper_bgcolor="white")
    st.plotly_chart(fig_coef, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Predicted spend by DNA segment")
    rf_fp = [c for c in reg_feats if c in clean.columns]
    pred_all = rf_reg.predict(clean[rf_fp].fillna(0))
    tmp = clean.copy(); tmp["pred_spend"] = pred_all
    ss = tmp.groupby("dna_segment")["pred_spend"].mean().sort_values(ascending=False).reset_index()
    fig_ss = go.Figure(go.Bar(
        x=ss["dna_segment"],y=ss["pred_spend"],
        marker_color=[CLUSTER_COLORS.get(s,"#888") for s in ss["dna_segment"]],
        text=["Rs"+f"{v:,.0f}" for v in ss["pred_spend"]],textposition="outside",
    ))
    fig_ss.update_layout(height=310,xaxis_title=None,
                          yaxis=dict(title="Avg predicted spend (Rs)",showgrid=True,gridcolor="#eee"),
                          plot_bgcolor="white",paper_bgcolor="white",margin=dict(t=10,b=10))
    st.plotly_chart(fig_ss, use_container_width=True)

    st.markdown('<div class="insight"><strong>Regression insight:</strong> Income and lifestyle spend are the strongest predictors. NPS proxy is a powerful predictor — loyal advocates spend more. Credit card users have the highest predicted spend.</div>',
                unsafe_allow_html=True)

# ── TAB 4: LIVE PREDICTION ───────────────────────────────────────────
with tab4:
    st.subheader("Live prediction — enter a customer profile")

    lc1,lc2,lc3 = st.columns(3)
    with lc1:
        inp_age    = st.select_slider("Age group",[2,3,4,5,6,7],value=3,
                                       format_func=lambda x:{2:"13-17",3:"18-22",4:"23-28",
                                                              5:"29-35",6:"36-45",7:"46+"}[x])
        inp_city   = st.select_slider("City tier",[1,2,3,4,5],
                                       format_func=lambda x:{1:"Metro",2:"Tier1",3:"Tier2",
                                                              4:"Tier3",5:"Rural"}[x])
        inp_income = st.select_slider("Monthly income (Rs)",[2500,10000,22500,45000,80000,120000],
                                       format_func=lambda x:f"Rs{x:,}")
    with lc2:
        inp_stress = st.slider("Stress score (0-16)",0,16,8)
        inp_open   = st.slider("Openness (1-5)",1,5,3)
        inp_nps    = st.slider("NPS proxy (0-10)",0,10,6)
    with lc3:
        inp_books  = st.select_slider("Books/month",[0,1,2.5,5,8])
        inp_switch = st.slider("Switching tendency (1-4)",1,4,2)
        inp_perso  = st.slider("Personalization importance (1-5)",1,5,4)

    if st.button("Predict", type="primary"):
        if "clf_results" not in st.session_state:
            with st.spinner("Training..."):
                res2,f2,sc2,rf2,dt2 = train_classifiers(clean)
                st.session_state["clf_results"] = (res2,f2,sc2,rf2,dt2)
        if "reg_results" not in st.session_state:
            with st.spinner("Training..."):
                rr2,rf2_f,rs2,rfr2,rc2 = train_regressors(clean)
                st.session_state["reg_results"] = (rr2,rf2_f,rs2,rfr2,rc2)

        clf_res2,clf_f2,_,rf2,_ = st.session_state["clf_results"]
        reg_res2,reg_f2,_,rfr2,_ = st.session_state["reg_results"]

        base = {f:0 for f in clf_f2}
        base.update({
            "age_group":inp_age,"city_tier":inp_city,"monthly_income_midpoint":inp_income,
            "stress_score":inp_stress,"openness_score":inp_open,"nps_proxy":inp_nps,
            "books_per_month":inp_books,"switching_tendency":inp_switch,
            "personalization_importance":inp_perso,
            "conscientiousness_score":3,"neuroticism_score":max(1,inp_stress//3),
            "agreeableness_score":3,"lifestyle_spend":inp_income*0.08,
            "purchase_intent":2,"platform_interest":2,
            "barrier_price":int(inp_income<15000),"barrier_trust":int(inp_nps<5),
            "barrier_delivery":int(inp_city>=3),"subscription_interest":2,
            "impulse_buying":2,"discovery_social":int(inp_open>=4),
            "shops_instagram":int(inp_open>=4),
        })
        Xcl = pd.DataFrame([base])[clf_f2].fillna(0)
        prob = float(rf2.predict_proba(Xcl)[0][1])

        base_r = {f:0 for f in reg_f2}
        base_r.update({k:v for k,v in base.items() if k in reg_f2})
        Xrg = pd.DataFrame([base_r])[reg_f2].fillna(0)
        pred_spend = float(rfr2.predict(Xrg)[0])

        pr1,pr2,pr3 = st.columns(3)
        buy_color = "#1A6B5A" if prob>=0.5 else "#D45379"
        buy_label = "Will buy" if prob>=0.5 else "Won't buy"
        pr1.markdown(f'<div class="mcard" style="border-top:4px solid {buy_color}"><div class="mval" style="color:{buy_color}">{buy_label}</div><div class="mlbl">Purchase intent</div></div>',
                     unsafe_allow_html=True)
        pr2.markdown(f'<div class="mcard"><div class="mval">{prob*100:.1f}%</div><div class="mlbl">Buy probability</div></div>',
                     unsafe_allow_html=True)
        pr3.markdown(f'<div class="mcard"><div class="mval">Rs{pred_spend:,.0f}</div><div class="mlbl">Predicted max spend</div></div>',
                     unsafe_allow_html=True)

        if inp_stress>=10: est="Midnight Escapist"
        elif inp_income>=45000 and inp_open<=3: est="Productivity Achiever"
        elif inp_open>=4: est="Curious Explorer"
        else: est="Emotional Reader"
        ec = CLUSTER_COLORS.get(est,"#888")
        st.markdown(f'<div style="margin-top:12px;border-left:4px solid {ec};background:#faf8f4;border-radius:0 8px 8px 0;padding:12px 16px;"><strong>Estimated DNA segment:</strong> <span style="color:{ec};font-weight:600;margin-left:8px">{est}</span></div>',
                    unsafe_allow_html=True)
