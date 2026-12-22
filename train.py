from pathlib import Path
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "water_potability.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Put water_potability.csv inside the dataset folder."
    )

df = pd.read_csv(DATA_PATH)
target = "Potability"

if target not in df.columns:
    raise ValueError(f"Expected target column '{target}'. Found: {list(df.columns)}")

# Remove rows with missing target labels; features are imputed inside the pipeline.
df = df.dropna(subset=[target]).copy()
X = df.drop(columns=[target])
y = df[target].astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Potability must contain only 0 and 1.")

# Keep the feature names and order for the Streamlit app.
feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1
    ))
])

pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
proba = pipeline.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "roc_auc": float(roc_auc_score(y_test, proba)),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "classification_report": classification_report(
        y_test, pred, output_dict=True, zero_division=0
    ),
    "feature_names": feature_names,
    "test_rows": int(len(y_test))
}

joblib.dump(pipeline, MODEL_DIR / "water_quality_model.joblib")
with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("Training completed.")
print(f"Test accuracy: {metrics['accuracy']:.3f}")
print(f"Test ROC-AUC: {metrics['roc_auc']:.3f}")
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))
print(f"Saved model to: {MODEL_DIR / 'water_quality_model.joblib'}")
