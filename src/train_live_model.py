"""
Train and evaluate the LIVE web-app dyslexia model.

The live model matches the 15-field feature schema the browser payloads send
(see src/ml_detector.extract_features):
    age, grade, language, device_type, family_history, calibration_quality,
    reading_speed, accuracy, fixation_mean_dur, fixation_count,
    saccade_mean_amp, regressions_count, scanpath_entropy,
    total_reading_time, errors_count
This is the schema of data/synthetic_eye_dyslexia_dataset.csv.

It is a SEPARATE model from the real-data ETDD70 model (126 per-task ROI
features, models/etdd70_pipeline.pkl) — a browser payload cannot produce
those real per-task features.

Pipeline step names ('pre', 'gb') are what src/ml_detector.predict() reads,
so keep them stable.

Run:  venv/Scripts/python src/train_live_model.py
Output:
  models/gb_eye_pipeline.pkl  - trained pipeline for the live app
  models/live_metrics.json    - cross-validated metrics
"""
import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                            precision_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "..", "data", "synthetic_eye_dyslexia_dataset.csv")
MODELS = os.path.join(BASE, "..", "models")

CATEGORICAL = ["language", "device_type"]
TARGET = "dyslexia"


def build_pipeline():
    df = pd.read_csv(DATA)
    numerical = [c for c in df.columns if c not in CATEGORICAL + [TARGET]]
    pre = ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CATEGORICAL),
    ])
    return Pipeline([
        ("pre", pre),
        ("gb", GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, random_state=42)),
    ])


def main():
    df = pd.read_csv(DATA)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    print(f"Live dataset: {X.shape[0]} rows x {X.shape[1]} features, "
          f"label balance: {y.value_counts().to_dict()}")

    pipeline = build_pipeline()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "dataset": "synthetic 15-field live schema (data/synthetic_eye_dyslexia_dataset.csv)",
        "cv_folds": 5,
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    print(f"\n5-fold CV results:\n{json.dumps(metrics, indent=2)}")

    pipeline.fit(X, y)
    os.makedirs(MODELS, exist_ok=True)
    import pickle
    with open(os.path.join(MODELS, "gb_eye_pipeline.pkl"), "wb") as f:
        pickle.dump(pipeline, f)
    with open(os.path.join(MODELS, "live_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved models/gb_eye_pipeline.pkl + models/live_metrics.json")


if __name__ == "__main__":
    main()
