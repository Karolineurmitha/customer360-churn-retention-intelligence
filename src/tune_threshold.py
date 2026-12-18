
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"

# Load dataset and calibrated model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predict churn probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Compare different thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

print("\n======================================")
print(" CUSTOMER360 - THRESHOLD COMPARISON")
print("======================================")

print(
    f"\n{'Threshold':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1 Score':<12}"
)

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    print(
        f"{threshold:<12.2f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
    )

    if threshold == 0.50:
        print("\nConfusion Matrix at 0.50:")
        print(confusion_matrix(y_test, predictions))

print("\n======================================")
print(" THRESHOLD ANALYSIS COMPLETED")
print("======================================")
