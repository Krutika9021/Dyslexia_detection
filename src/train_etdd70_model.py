"""
Train and evaluate the dyslexia classifier on the REAL ETDD70 dataset.

Same model architecture as the existing pipeline (StandardScaler +
GradientBoostingClassifier) so it can be used by src/ml_detector.py.

Run:  venv/Scripts/python src/train_etdd70_model.py
Output:
  models/etdd70_pipeline.pkl   - the trained sklearn pipeline
  models/etdd70_metrics.json   - cross-validated metrics + feature importance
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                            precision_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

BASE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(BASE, "..", "data", "ETDD70", "etdd70_features.csv")
MODELS = os.path.join(BASE, "..", "models")


def main():
    df = pd.read_csv(FEAT, index_col="subject_id")
    y = df["dyslexia"].astype(int)
    X = df.drop(columns=["dyslexia"])
    feature_names = list(X.columns)
    print(f"Training set: {X.shape[0]} subjects x {X.shape[1]} features, "
          f"balance: {y.value_counts().to_dict()}")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("gb", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42,
        )),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # --- 5-fold cross-validated evaluation (no test leakage) ---
    proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "dataset": "ETDD70 (Zenodo, CC-BY 4.0), 70 real subjects (35 dyslexic)",
        "cv_folds": 5,
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    print(f"\n5-fold CV results:\n{json.dumps(metrics, indent=2)}")

    # --- final fit on all data, save pipeline + importance ---
    pipeline.fit(X, y)
    os.makedirs(MODELS, exist_ok=True)
    import pickle
    with open(os.path.join(MODELS, "etdd70_pipeline.pkl"), "wb") as f:
        pickle.dump(pipeline, f)
    top_imp = sorted(
        zip(feature_names, pipeline.named_steps["gb"].feature_importances_),
        key=lambda t: t[1], reverse=True,
    )[:10]
    metrics["top_features"] = {k: round(v, 4) for k, v in top_imp}
    with open(os.path.join(MODELS, "etdd70_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nTop 10 features by importance:")
    for k, v in top_imp:
        print(f"  {v:.4f}  {k}")
    print(f"\nSaved models/etdd70_pipeline.pkl + models/etdd70_metrics.json")


if __name__ == "__main__":
    main()
