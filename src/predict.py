
from pathlib import Path

import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    model = joblib.load(MODEL_PATH)

    print("Trained model loaded successfully!")

    return model


def load_sample_customer():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found."
        )

    df = pd.read_csv(DATA_PATH)

    # Select one customer for demonstration
    customer = df.drop(columns=["Churn"]).iloc[[0]]

    return customer


def predict_churn(model, customer):
    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1]

    print("\n--- Customer Information ---")

    print("Tenure:", customer["tenure"].iloc[0], "months")
    print("Monthly Charges: $", customer["MonthlyCharges"].iloc[0])
    print("Contract:", customer["Contract"].iloc[0])

    print("\n--- Churn Prediction ---")

    if prediction == 1:
        print("Prediction: Customer is likely to CHURN")
    else:
        print("Prediction: Customer is likely to STAY")

    print(
        "Churn Probability:",
        round(probability * 100, 2),
        "%"
    )

    return prediction, probability


def main():
    print("CUSTOMER360 - CHURN PREDICTION SYSTEM")

    model = load_model()

    customer = load_sample_customer()

    predict_churn(model, customer)


if __name__ == "__main__":
    main()
