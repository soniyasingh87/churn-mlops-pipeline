import joblib, json
import pandas as pd
import numpy as np
import shap

from preprocess import preprocess, align_columns

_model     = None
_explainer = None
_feat_cols = None

def _load():
    global _model, _explainer, _feat_cols
    if _model is None:
        _model     = joblib.load("model/xgb_churn_model.pkl")
        _explainer = shap.TreeExplainer(_model)
        _feat_cols = json.load(open("model/feature_cols.json"))
    return _model, _explainer, _feat_cols

def predict_single(customer_dict: dict) -> dict:
    """
    Takes a dict of raw customer features (before preprocessing).
    Returns churn probability, risk level, and top SHAP drivers.
    """
    m, exp, cols = _load()

    df_raw = pd.DataFrame([customer_dict])
    df_proc = preprocess(df_raw)
    df_proc = align_columns(df_proc, cols)

    proba = float(m.predict_proba(df_proc)[0][1])
    pred  = int(proba >= 0.5)

    if proba >= 0.7:
        risk = "High"
    elif proba >= 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    shap_vals = exp.shap_values(df_proc)[0]
    shap_df = pd.DataFrame({
        "feature"      : cols,
        "shap_value"   : shap_vals,
        "feature_value": df_proc.iloc[0].values
    })
    shap_df["abs"] = shap_df["shap_value"].abs()
    shap_df = shap_df.sort_values("abs", ascending=False).head(10)

    return {
        "churn_probability": round(proba, 4),
        "churn_prediction" : pred,
        "risk_level"       : risk,
        "shap_df"          : shap_df
    }
