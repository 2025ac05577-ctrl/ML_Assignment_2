from pathlib import Path
import json
import pickle
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix, classification_report

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
MODEL_DIR.mkdir(exist_ok=True)

# Load the Breast Cancer Wisconsin dataset
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target


# Create a stratified 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, random_state=42))
    ]),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=42),
    "kNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=7))
    ]),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
}

rows = []
# Train each classifier and calculate the required evaluation metrics
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    rows.append({
        "ML Model Name": name,
        "Accuracy": accuracy_score(y_test, pred),
        "AUC": roc_auc_score(y_test, proba),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1 Score": f1_score(y_test, pred),
        "MCC": matthews_corrcoef(y_test, pred)
    })
    print(f"\n{name}")
    print(classification_report(y_test, pred, target_names=["malignant", "benign"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    with open(MODEL_DIR / f"{name.lower().replace(' ', '_')}.pkl", "wb") as f:
        pickle.dump(model, f)

pd.DataFrame(rows).to_csv(BASE / "model_metrics.csv", index=False)
test_df = X_test.copy()
test_df["diagnosis"] = y_test.map({0: "malignant", 1: "benign"})
test_df.to_csv(BASE / "test_data.csv", index=False)

metadata = {
    "target_column": "diagnosis",
    "feature_columns": list(X.columns),
    "target_mapping": {"malignant": 0, "benign": 1},
    "random_state": 42,
    "test_size": 0.20,
    "models": list(models.keys())
}
(MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
print("\nSaved models, test_data.csv and model_metrics.csv.")
