"""
Model Training, Cross-Validation & SHAP Pipeline
================================================
Compares baseline models, trains an RF + XGBoost ensemble, performs Stratified K-Fold CV,
and computes SHAP explainability values.
"""

import os
import sys
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import xgboost as xgb
import shap

from etl_pipeline import run_etl_pipeline, DATA_DIR, DB_PATH
from feature_engineering import build_features, get_feature_column_names

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

def train_and_evaluate_models():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Step 1: Run ETL if needed & Load Data
    if not os.path.exists(DB_PATH):
        raw_df = run_etl_pipeline()
    else:
        conn = sqlite3.connect(DB_PATH)
        try:
            raw_df = pd.read_sql("SELECT * FROM cleaned_students", conn)
        except Exception:
            raw_df = run_etl_pipeline()
        finally:
            conn.close()

    print("🔧 [Training Pipeline] Building Engineered Features...")
    df = build_features(raw_df)
    feature_cols = get_feature_column_names()
    
    X = df[feature_cols]
    y_raw = df["recommended_career"]

    # Step 2: Encode Target
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    # Save Label Encoder and Feature Columns
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"📊 Dataset Size: {len(X)} records | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"🎯 Target Classes ({len(le.classes_)}): {list(le.classes_)}")

    # Step 3: Define Models (Baselines & Advanced)
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True, kernel="rbf", C=2.0, random_state=42))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=180, max_depth=14, min_samples_split=3, random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=160, max_depth=6, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, random_state=42,
            eval_metric="mlogloss", n_jobs=-1
        )
    }

    # Step 4: Baseline K-Fold Cross-Validation Comparison
    print("\n⚔️ [Model Comparison] Running 5-Fold Stratified Cross-Validation on Baselines...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    benchmark_results = {}

    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=cv, scoring=["accuracy", "f1_weighted"], n_jobs=-1
        )
        mean_acc = float(np.mean(scores["test_accuracy"]))
        std_acc = float(np.std(scores["test_accuracy"]))
        mean_f1 = float(np.mean(scores["test_f1_weighted"]))
        benchmark_results[name] = {
            "cv_accuracy_mean": round(mean_acc * 100, 2),
            "cv_accuracy_std": round(std_acc * 100, 2),
            "cv_f1_mean": round(mean_f1 * 100, 2),
            "fold_accuracies": [round(float(s) * 100, 2) for s in scores["test_accuracy"]]
        }
        print(f"   • {name:25s}: Accuracy = {mean_acc*100:.2f}% (±{std_acc*100:.2f}%), F1 = {mean_f1*100:.2f}%")

    # Step 5: Build Soft-Voting Ensemble (Random Forest + XGBoost)
    print("\n🤝 [Ensemble Modeling] Training RF + XGBoost Soft Voting Ensemble...")
    rf_best = RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=2,
        random_state=42, n_jobs=-1
    )
    xgb_best = xgb.XGBClassifier(
        n_estimators=180, max_depth=6, learning_rate=0.07,
        subsample=0.85, colsample_bytree=0.85, random_state=42,
        eval_metric="mlogloss", n_jobs=-1
    )

    ensemble = VotingClassifier(
        estimators=[("rf", rf_best), ("xgb", xgb_best)],
        voting="soft",
        weights=[1.0, 1.2]
    )

    # 5-Fold CV on Ensemble
    ensemble_cv_scores = cross_validate(
        ensemble, X, y, cv=cv, scoring=["accuracy", "f1_weighted"], n_jobs=-1
    )
    ens_mean_acc = float(np.mean(ensemble_cv_scores["test_accuracy"]))
    ens_std_acc = float(np.std(ensemble_cv_scores["test_accuracy"]))
    ens_mean_f1 = float(np.mean(ensemble_cv_scores["test_f1_weighted"]))

    benchmark_results["RF + XGBoost Ensemble"] = {
        "cv_accuracy_mean": round(ens_mean_acc * 100, 2),
        "cv_accuracy_std": round(ens_std_acc * 100, 2),
        "cv_f1_mean": round(ens_mean_f1 * 100, 2),
        "fold_accuracies": [round(float(s) * 100, 2) for s in ensemble_cv_scores["test_accuracy"]]
    }
    print(f"   🏆 RF + XGBoost Ensemble: Accuracy = {ens_mean_acc*100:.2f}% (±{ens_std_acc*100:.2f}%), F1 = {ens_mean_f1*100:.2f}%")

    # Fit ensemble on train set and test on hold-out test set
    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_f1 = float(f1_score(y_test, y_pred, average="weighted"))

    # Also fit individual models for direct access / SHAP analysis
    rf_best.fit(X_train, y_train)
    xgb_best.fit(X_train, y_train)

    print(f"\n✅ Final Holdout Test Accuracy: {test_accuracy*100:.2f}% | Test F1-Score: {test_f1*100:.2f}%")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred).tolist()
    cls_report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)

    # Step 6: SHAP Explainability Engine
    print("\n🧠 [SHAP Explainability] Computing TreeSHAP Values for Ensemble Tree Component...")
    explainer = shap.TreeExplainer(rf_best)
    # Take representative background sample for explainers
    background_sample = X_train.sample(min(150, len(X_train)), random_state=42)
    
    # Save SHAP explainer & background sample
    joblib.dump(explainer, os.path.join(MODELS_DIR, "shap_explainer.joblib"))
    background_sample.to_csv(os.path.join(MODELS_DIR, "shap_background.csv"), index=False)

    # Save Models
    joblib.dump(ensemble, os.path.join(MODELS_DIR, "ensemble_model.joblib"))
    joblib.dump(rf_best, os.path.join(MODELS_DIR, "rf_model.joblib"))
    joblib.dump(xgb_best, os.path.join(MODELS_DIR, "xgb_model.joblib"))

    # Compile comprehensive metrics JSON
    metrics_data = {
        "target_accuracy": "92.0%",
        "test_accuracy": round(test_accuracy * 100, 2),
        "test_f1": round(test_f1 * 100, 2),
        "ensemble_cv_accuracy": round(ens_mean_acc * 100, 2),
        "ensemble_cv_std": round(ens_std_acc * 100, 2),
        "classes": list(le.classes_),
        "benchmark_comparison": benchmark_results,
        "confusion_matrix": cm,
        "classification_report": cls_report
    }

    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w") as f:
        json.dump(metrics_data, f, indent=2)

    print(f"✨ [Model Training] All models, metrics, and SHAP explainers saved to {MODELS_DIR}")
    return metrics_data

if __name__ == "__main__":
    train_and_evaluate_models()
