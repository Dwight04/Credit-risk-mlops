import os
import pandas as pd
import numpy as np
from pathlib import Path
import mlflow
import mlflow.xgboost
from mlflow.models.signature import infer_signature
import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import joblib
import yaml
import requests

# Paths
RAW_DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# MLflow settings
EXPERIMENT_NAME = "credit-risk-scoring"
MODEL_NAME = "credit-risk-xgboost"

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

# XGBoost parameters
PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "scale_pos_weight": 10,
    "early_stopping_rounds": 20,
    "random_state": 42
}

def load_data():
    df = pd.read_csv(RAW_DATA_DIR / "cs-training.csv", index_col=0)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def preprocess(df):
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1)
    df["DebtRatio"] = df["DebtRatio"].clip(0, 1)
    df["TotalLate"] = (
        df["NumberOfTime30-59DaysPastDueNotWorse"]
        + df["NumberOfTime60-89DaysPastDueNotWorse"]
        + df["NumberOfTimes90DaysLate"]
    )
    df["IncomePerDependent"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    return df

def compute_ks(y_true, y_pred):
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    df = df.sort_values("y_pred", ascending=False).reset_index(drop=True)
    df["cum_bad"] = (df["y_true"] == 1).cumsum() / (df["y_true"] == 1).sum()
    df["cum_good"] = (df["y_true"] == 0).cumsum() / (df["y_true"] == 0).sum()
    ks = (df["cum_bad"] - df["cum_good"]).abs().max()
    return round(ks, 4)

def compute_gini(auc):
    return round(2 * auc - 1, 4)

def train():
    df = load_data()
    df = preprocess(df)
    TARGET = "SeriousDlqin2yrs"
    FEATURES = [c for c in df.columns if c != TARGET]
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_test, y_test, test_size=0.5, random_state=42, stratify=y_test)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="xgboost-baseline") as run:
        mlflow.log_params(PARAMS)
        mlflow.log_input(mlflow.data.from_pandas(df, targets=TARGET, name="cs-training"), context="training")
        model = xgb.XGBClassifier(**PARAMS)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc = round(roc_auc_score(y_test, y_pred_proba), 4)
        ks = compute_ks(y_test.values, y_pred_proba)
        gini = compute_gini(auc)
        val_auc = round(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]), 4)
        mlflow.log_metric("val_auc", val_auc)
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("ks_statistic", ks)
        mlflow.log_metric("gini", gini)
        print(f"\nModel Performance:")
        print(f"  AUC:           {auc}")
        print(f"  Val AUC:       {val_auc}")
        print(f"  KS-Statistic:  {ks}")
        print(f"  Gini:          {gini}")
        signature = infer_signature(X_train, y_pred_proba)
        mlflow.xgboost.log_model(model, name="model", signature=signature, registered_model_name=MODEL_NAME)
        joblib.dump(model, MODEL_DIR / "model.joblib")
        baseline_scores = model.predict_proba(X_train)[:, 1]
        np.save(MODEL_DIR / "baseline_scores.npy", baseline_scores)
        import json
        with open(MODEL_DIR / "baseline_metrics.json", "w") as f:
            json.dump({"auc": float(auc), "val_auc": float(val_auc)}, f)
        X_test.assign(SeriousDlqin2yrs=y_test).to_csv(MODEL_DIR / "test_data.csv", index=False)
        print(f"MLflow Run ID: {run.info.run_id}")
    return model, X_test, y_test

if __name__ == "__main__":
    train()
