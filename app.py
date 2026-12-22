from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "water_quality_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

st.set_page_config(page_title="Water Quality Prediction", page_icon="💧", layout="wide")
st.title("💧 Water Quality Prediction")
st.write(
    "Enter laboratory measurements to get a machine-learning classification "
    "based on the training dataset."
)

if not MODEL_PATH.exists():
    st.error("Model file not found. First run: python train.py")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH, encoding="utf-8") as f:
    metrics = json.load(f)

feature_names = metrics["feature_names"]

# Typical dataset ranges are used as convenient starting values, not safety limits.
defaults = {
    "ph": 7.0,
    "Hardness": 200.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": 333.0,
    "Conductivity": 400.0,
    "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0,
    "Turbidity": 4.0,
}

st.subheader("Enter water parameters")
with st.form("prediction_form"):
    cols = st.columns(3)
    values = {}
    for i, name in enumerate(feature_names):
        with cols[i % 3]:
            values[name] = st.number_input(
                name,
                value=float(defaults.get(name, 0.0)),
                format="%.4f",
                help="Enter a measured value in the same units and format as the dataset."
            )
    submitted = st.form_submit_button("Predict potability", type="primary")

if submitted:
    sample = pd.DataFrame([[values[name] for name in feature_names]], columns=feature_names)
    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0][1])

    st.subheader("Model result")
    if prediction == 1:
        st.success(f"Model prediction: POTABLE class (1) — estimated class probability {probability:.1%}")
    else:
        st.warning(f"Model prediction: NON-POTABLE class (0) — estimated potable-class probability {probability:.1%}")

    st.info(
        "Important: This is an educational model trained on a public dataset. "
        "It is not a drinking-water safety certificate. Do not use this prediction "
        "to decide whether water is safe to drink. Use accredited laboratory testing "
        "and applicable drinking-water standards."
    )

st.divider()
st.subheader("Model evaluation")
c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
c2.metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}")
c3.metric("Test samples", metrics["test_rows"])
st.caption("Metrics are calculated on a held-out test split. Performance on other locations or water sources may differ.")

with st.expander("View confusion matrix and classification report"):
    st.write("Confusion matrix (rows = actual class, columns = predicted class):")
    st.dataframe(pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    ))
    st.json(metrics["classification_report"])

st.divider()
st.subheader("Batch prediction from CSV")
st.write("Upload a CSV containing the nine feature columns used by the dataset. The target column is not required.")
uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
if uploaded is not None:
    batch = pd.read_csv(uploaded)
    missing = [name for name in feature_names if name not in batch.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
    else:
        batch_input = batch[feature_names].copy()
        batch["Predicted_Potability"] = model.predict(batch_input)
        batch["Potable_Class_Probability"] = model.predict_proba(batch_input)[:, 1]
        st.dataframe(batch.head(100), use_container_width=True)
        st.download_button(
            "Download predictions",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="water_quality_predictions.csv",
            mime="text/csv"
        )
