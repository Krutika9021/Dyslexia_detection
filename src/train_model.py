import os
import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../data/training_from_sessions.csv")
MODEL_PATH = os.path.join(BASE_DIR, "../models/dyslexia_model.pkl")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["presence_of_dyslexia"])
y = df["presence_of_dyslexia"]

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("gb", GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.08,
        random_state=42
    ))
])

pipeline.fit(X, y)

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)

print(f"✅ Model trained & saved at: {MODEL_PATH}")
