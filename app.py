import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import json, os
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Churn MLOps Pipeline", page_icon="📉", layout="wide")

@st.cache_resource
def load_artifacts():
    import joblib, shap
    model     = joblib.load("model/xgb_churn_model.pkl")
    feat_cols = json.load(open("model/feature_cols.json"))
    metrics   = json.load(open("model/metrics.json"))
    fi_df     = pd.read_csv("model/feature_importance.csv")
    test_df   = pd.read_csv("model/test_predictions.csv")
    explainer = shap.TreeExplainer(model)
    return model, feat_cols, metrics, fi_df, test_df, explainer

if not os.path.exists("model/xgb_churn_model.pkl"):
    st.error("Model not found. Please run `python train.py` first.")
    st.stop()

model, feat_cols, metrics, fi_df, test_df, explainer = load_artifacts()

st.title("📉 Customer Churn MLOps Pipeline")
st.markdown("XGBoost · SHAP Explainability · MLflow Tracking")
st.divider()

c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("Accuracy",  f"{metrics['accuracy']:.2%}")
c2.metric("ROC-AUC",   f"{metrics['roc_auc']:.4f}")
c3.metric("Precision", f"{metrics['precision']:.2%}")
c4.metric("Recall",    f"{metrics['recall']:.2%}")
c5.metric("F1 Score",  f"{metrics['f1']:.4f}")
st.divider()

tab1, tab2, tab3 = st.tabs(["📊 Model Performance","🔍 Individual Prediction","📋 Batch Prediction"])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Feature Importance (Top 15)")
        fig_fi = px.bar(fi_df.head(15).sort_values("importance"),
                        x="importance", y="feature", orientation="h",
                        color="importance", color_continuous_scale="teal")
        st.plotly_chart(fig_fi, use_container_width=True)
    with col_b:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(test_df["actual"], test_df["predicted"])
        fig_cm = px.imshow(cm, labels=dict(x="Predicted", y="Actual"),
                           x=["No Churn","Churned"], y=["No Churn","Churned"],
                           color_continuous_scale="greens", text_auto=True)
        st.plotly_chart(fig_cm, use_container_width=True)

    if os.path.exists("plots/shap_summary.png"):
        st.subheader("SHAP Summary Plot")
        st.image("plots/shap_summary.png", use_container_width=True)

    st.subheader("Churn Probability Distribution")
    fig_dist = px.histogram(test_df, x="probability",
                            color=test_df["actual"].map({1:"Churned",0:"Stayed"}),
                            nbins=40, barmode="overlay", opacity=0.7,
                            color_discrete_map={"Churned":"#E24B4A","Stayed":"#1D9E75"})
    st.plotly_chart(fig_dist, use_container_width=True)

with tab2:
    st.subheader("Predict Churn for a Single Customer")
    c1,c2,c3 = st.columns(3)
    with c1:
        tenure      = st.slider("Tenure (months)", 0, 72, 12)
        monthly_chg = st.number_input("Monthly Charges", 0.0, 200.0, 65.0)
        total_chg   = st.number_input("Total Charges", 0.0, 10000.0, 780.0)
        senior      = st.selectbox("Senior Citizen", [0, 1])
    with c2:
        contract     = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
        internet_svc = st.selectbox("Internet Service", ["Fiber optic","DSL","No"])
        payment_mth  = st.selectbox("Payment Method", ["Electronic check","Mailed check",
                       "Bank transfer (automatic)","Credit card (automatic)"])
    with c3:
        partner   = st.selectbox("Partner", ["Yes","No"])
        dependents= st.selectbox("Dependents", ["Yes","No"])
        paperless = st.selectbox("Paperless Billing", ["Yes","No"])
        phone_svc = st.selectbox("Phone Service", ["Yes","No"])

    if st.button("🔮 Predict Churn", type="primary"):
        from predict import predict_single
        customer = {
            "tenure": tenure, "MonthlyCharges": monthly_chg,
            "TotalCharges": total_chg, "SeniorCitizen": senior,
            "Contract": contract, "InternetService": internet_svc,
            "PaymentMethod": payment_mth, "Partner": partner,
            "Dependents": dependents, "PaperlessBilling": paperless,
            "PhoneService": phone_svc, "gender": "Male",
            "MultipleLines": "No", "OnlineSecurity": "No",
            "OnlineBackup": "No", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        }
        result = predict_single(customer)
        proba  = result["churn_probability"]
        risk   = result["risk_level"]
        color  = {"High":"#E24B4A","Medium":"#EF9F27","Low":"#1D9E75"}[risk]

        st.divider()
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown(f"### Churn Probability: **{proba:.1%}**")
            st.markdown(f'<span style="background:{color};color:#fff;padding:6px 16px;'
                        f'border-radius:6px;font-size:15px;font-weight:500">'
                        f'Risk Level: {risk}</span>', unsafe_allow_html=True)
            st.progress(proba)
        with rc2:
            shap_df = result["shap_df"]
            fig_shap = px.bar(shap_df.sort_values("shap_value"),
                              x="shap_value", y="feature", orientation="h",
                              color="shap_value",
                              color_continuous_scale=["#1D9E75","#fff","#E24B4A"],
                              title="Top SHAP Drivers")
            fig_shap.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig_shap, use_container_width=True)

with tab3:
    st.subheader("Batch Churn Prediction")
    uploaded = st.file_uploader("Upload CSV", type="csv")
    if uploaded:
        from preprocess import preprocess, align_columns
        df_up   = pd.read_csv(uploaded)
        df_proc = preprocess(df_up)
        df_proc = align_columns(df_proc, feat_cols)
        proba_batch = model.predict_proba(df_proc)[:, 1]
        df_up["Churn_Probability"] = proba_batch.round(4)
        df_up["Risk_Level"] = pd.cut(proba_batch, bins=[0,0.4,0.7,1.0],
                                      labels=["Low","Medium","High"])
        df_up["Churn_Prediction"] = (proba_batch >= 0.5).astype(int)
        st.dataframe(df_up[["Churn_Probability","Risk_Level","Churn_Prediction"]].head(20),
                     use_container_width=True)
        fig_risk = px.pie(df_up, names="Risk_Level",
                          color_discrete_map={"High":"#E24B4A","Medium":"#EF9F27","Low":"#1D9E75"})
        st.plotly_chart(fig_risk, use_container_width=True)
        st.download_button("⬇️ Download Predictions", df_up.to_csv(index=False),
                           "churn_predictions.csv", "text/csv")
