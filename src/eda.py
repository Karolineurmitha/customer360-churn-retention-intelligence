
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_customer_churn.csv"
OUTPUT_DIR = BASE_DIR / "data" / "eda_charts"

# Create folder for charts
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Chart appearance
sns.set_theme(style="whitegrid")


def load_data():
    """Load the cleaned customer dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("EDA dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


def plot_churn_distribution(df):
    """Visualize the overall churn distribution."""

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Churn"
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "churn_distribution.png")
    plt.show()


def plot_churn_by_contract(df):
    """Compare churn across contract types."""

    plt.figure(figsize=(9, 5))

    sns.countplot(
        data=df,
        x="Contract",
        hue="Churn"
    )

    plt.title("Customer Churn by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "churn_by_contract.png")
    plt.show()


def plot_tenure_vs_churn(df):
    """Compare customer tenure for churned and retained customers."""

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="tenure"
    )

    plt.title("Customer Tenure vs Churn")
    plt.xlabel("Churn")
    plt.ylabel("Tenure (Months)")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "tenure_vs_churn.png")
    plt.show()


def plot_monthly_charges_vs_churn(df):
    """Compare monthly charges across churn groups."""

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges"
    )

    plt.title("Monthly Charges vs Churn")
    plt.xlabel("Churn")
    plt.ylabel("Monthly Charges")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "monthly_charges_vs_churn.png")
    plt.show()


def plot_churn_by_payment_method(df):
    """Compare churn across payment methods."""

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x="PaymentMethod",
        hue="Churn"
    )

    plt.title("Customer Churn by Payment Method")
    plt.xlabel("Payment Method")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "churn_by_payment_method.png")
    plt.show()


def main():
    df = load_data()

    print("\nGenerating EDA visualizations...")

    plot_churn_distribution(df)
    plot_churn_by_contract(df)
    plot_tenure_vs_churn(df)
    plot_monthly_charges_vs_churn(df)
    plot_churn_by_payment_method(df)

    print("\nEDA completed successfully!")
    print("Charts saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
