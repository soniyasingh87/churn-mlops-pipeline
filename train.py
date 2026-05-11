import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              precision_score, recall_score,
                              f1_score, confusion_matrix)
from xgboost import XGBClassifier
import shap

from preprocess import load_data, preprocess, get_features_and_target # This line is causing the error

os.makedirs("model", exist_ok=True)
os.makedirs("plots", exist_ok=True)

mlflow.set_experiment("churn-prediction")

def train():
    print("Loading data...")
    # Assuming load_data, preprocess, and get_features_and_target are available from a previously executed cell
    df_raw  = load_data("/content/data/telco_churn.csv")
    df      = preprocess(df_raw)
    X, y, feature_cols = get_features_and_target(df)

    json.dump(feature_cols, open("model/feature_cols.json","w"))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)} | Churn rate: {y.mean():.2%}")

    with mlflow.start_run(run_name="xgboost-churn-v1"):
        params = {
            "n_estimators"      : 200,
            "max_depth"         : 5,
            "learning_rate"     : 0.05,
            "subsample"         : 0.8,
            "colsample_bytree"  : 0.8,
            "scale_pos_weight"  : round((y==0).sum() / (y==1).sum(), 2),
            "random_state"      : 42,
            "eval_metric"       : "logloss",
            "use_label_encoder" : False,
        }
        model = XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )

        # ── Metrics ──────────────────────────────────────
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy"  : round(accuracy_score(y_test, y_pred), 4),
            "roc_auc"   : round(roc_auc_score(y_test, y_proba), 4),
            "precision" : round(precision_score(y_test, y_pred), 4),
            "recall"    : round(recall_score(y_test, y_pred), 4),
            "f1"        : round(f1_score(y_test, y_pred), 4),
            "churn_rate": round(float(y.mean()), 4),
            "train_size": int(len(X_train)),
            "test_size" : int(len(X_test)),
        }
        mlflow.log_params(params)
        mlflow.log_metrics({k:v for k,v in metrics.items()
                            if isinstance(v, float)})
        mlflow.sklearn.log_model(model, "model")

        print("\n" + "="*40)
        for k, v in metrics.items():
            print(f"  {k:<12}: {v}")
        print("="*40)

        json.dump(metrics, open("/content/model/metrics.json","w"))

        # ── Save model ───────────────────────────────────
        joblib.dump(model, "/content/model/xgb_churn_model.pkl")

        # ── SHAP Summary Plot ────────────────────────────
        print("\nGenerating SHAP plots...")
        explainer  = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_values, X_test,
                          show=False, max_display=15)
        plt.tight_layout()
        plt.savefig("/content/plots/shap_summary.png", dpi=150,
                    bbox_inches='tight')
        plt.close()
        mlflow.log_artifact("/content/plots/shap_summary.png")

        # ── Feature Importance CSV ───────────────────────
        fi = pd.Series(model.feature_importances_,
                       index=feature_cols)
        fi.sort_values(ascending=False)\
          .head(20)\
          .reset_index()\
          .rename(columns={'index':'feature', 0:'importance'})\
          .to_csv("/content/model/feature_importance.csv", index=False)

        # ── Save test predictions for dashboard ──────────
        pred_df = X_test.copy()
        pred_df['actual']      = y_test.values
        pred_df['predicted']   = y_pred
        pred_df['probability'] = y_proba
        pred_df.to_csv("/content/model/test_predictions.csv", index=False)

        print("\nDone! Run: streamlit run app.py")
        return model, metrics

if __name__ == "__main__":
    train()
