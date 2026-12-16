
import pandas as pd
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" /
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" /
    "cleaned_customer_churn.csv"
)


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():
    """Load the original customer churn dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print(f"Original dataset shape: {df.shape}")

    return df


# ==========================================
# 3. CLEAN DATA
# ==========================================

def clean_data(df):
    """Clean and prepare customer data."""

    print("\n--- Starting Data Cleaning ---")

    df = df.copy()

    # Check duplicate customer IDs
    duplicate_ids = df["customerID"].duplicated().sum()

    print(f"\nDuplicate customer IDs: {duplicate_ids}")

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Check missing values
    print("\nMissing values before cleaning:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # Remove rows with missing TotalCharges
    df = df.dropna(subset=["TotalCharges"])

    # Check duplicate IDs again
    print(
        "\nDuplicate customer IDs after cleaning:",
        df["customerID"].duplicated().sum()
    )

    # Remove customer ID only after cleaning
    df = df.drop(columns=["customerID"])

    # Verify missing values
    print("\nMissing values after cleaning:")
    print(df.isnull().sum().sum())

    print("\nCleaned dataset shape:")
    print(df.shape)

    return df


# ==========================================
# 4. EXPLORE DATA
# ==========================================

def explore_data(df):
    """Explore customer churn patterns."""

    print("\n--- Churn Distribution ---")
    print(df["Churn"].value_counts())

    print("\n--- Churn Percentage ---")
    print(
        df["Churn"].value_counts(normalize=True) * 100
    )

    print("\n--- Customer Statistics ---")
    print(
        df[
            ["tenure", "MonthlyCharges", "TotalCharges"]
        ].describe()
    )

    print("\n--- Contract Distribution ---")
    print(df["Contract"].value_counts())

    print("\n--- Churn by Contract ---")
    print(
        pd.crosstab(
            df["Contract"],
            df["Churn"],
            normalize="index"
        ) * 100
    )


# ==========================================
# 5. SAVE CLEANED DATA
# ==========================================

def save_data(df):
    """Save the cleaned dataset."""

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCleaned dataset saved successfully!")
    print(f"Saved location: {OUTPUT_PATH}")


# ==========================================
# 6. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    customer_data = load_data()

    cleaned_data = clean_data(customer_data)

    explore_data(cleaned_data)

    save_data(cleaned_data)

    print("\nData preprocessing completed successfully!")
