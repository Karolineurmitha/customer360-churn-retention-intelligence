
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "cleaned_customer_churn.csv"
MODEL_PATH = PROJECT_DIR / "models" / "best_churn_model.joblib"

# Load dataset and trained model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Display evaluation metrics
print("\n======================================")
print(" CUSTOMER360 - MODEL VALIDATION")
print("======================================")

print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Stay", "Churn"]
))

# Show five real customer records and their actual outcomes
results = X_test.copy()

results["Actual"] = y_test.map({0: "Stay", 1: "Churn"})
results["Predicted"] = pd.Series(y_pred, index=X_test.index).map(
    {0: "Stay", 1: "Churn"}
)
results["Churn Probability (%)"] = (y_prob * 100).round(2)

print("\nFive Real Customer Predictions:")
print(
    results[
        [
            "tenure",
            "Contract",
            "MonthlyCharges",
            "TotalCharges",
            "Actual",
            "Predicted",
            "Churn Probability (%)"
        ]
    ].head(5).to_string(index=False)
)

print("\n======================================")
print(" VALIDATION COMPLETED")
print("======================================")
