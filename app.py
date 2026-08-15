import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix, classification_report

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"

st.set_page_config(page_title="ML Classification Model Comparator", page_icon="📊", layout="wide")
st.title("📊 ML Classification Model Comparator")
st.caption("Machine Learning Assignment 2 — interactive test-data evaluation")

with open(MODEL_DIR / "metadata.json", "r") as f:
    metadata = json.load(f)

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest": "random_forest.pkl"
}

@st.cache_resource
def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

st.sidebar.header("Controls")
uploaded = st.sidebar.file_uploader("Upload test data (CSV)", type=["csv"])
selected_model = st.sidebar.selectbox("Select classification model", list(MODEL_FILES.keys()))

if uploaded is None:
    st.info("Upload test_data.csv from the project folder to evaluate a model.")
    st.subheader("Required CSV columns")
    st.write(metadata["feature_columns"] + [metadata["target_column"]])
    st.stop()

df = pd.read_csv(uploaded)
target = metadata["target_column"]
features = metadata["feature_columns"]

missing = [c for c in features + [target] if c not in df.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()

X = df[features]
y_raw = df[target].astype(str).str.strip().str.lower()
mapping = {"malignant": 0, "benign": 1}
if not set(y_raw.unique()).issubset(mapping):
    st.error("The diagnosis column must contain only 'malignant' and 'benign'.")
    st.stop()

y = y_raw.map(mapping).astype(int)
model = load_model(MODEL_DIR / MODEL_FILES[selected_model])
pred = model.predict(X)
proba = model.predict_proba(X)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y, pred),
    "AUC": roc_auc_score(y, proba),
    "Precision": precision_score(y, pred, zero_division=0),
    "Recall": recall_score(y, pred, zero_division=0),
    "F1 Score": f1_score(y, pred, zero_division=0),
    "MCC": matthews_corrcoef(y, pred)
}

st.subheader(f"Results — {selected_model}")
cols = st.columns(3)
for i, (k, v) in enumerate(list(metrics.items())[:3]):
    cols[i].metric(k, f"{v:.4f}")
cols = st.columns(3)
for i, (k, v) in enumerate(list(metrics.items())[3:]):
    cols[i].metric(k, f"{v:.4f}")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], ["Malignant", "Benign"])
    ax.set_yticks([0, 1], ["Malignant", "Benign"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    st.pyplot(fig)

with col2:
    st.subheader("Classification Report")
    report = classification_report(y, pred, target_names=["malignant", "benign"], output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

st.subheader("Prediction Preview")
preview = df.copy()
preview["Actual"] = y.map({0: "malignant", 1: "benign"})
preview["Predicted"] = pd.Series(pred, index=df.index).map({0: "malignant", 1: "benign"})
preview["Benign Probability"] = np.round(proba, 4)
st.dataframe(preview.head(25), use_container_width=True)
st.caption(f"Rows evaluated: {len(df)} | Features used: {len(features)}")
