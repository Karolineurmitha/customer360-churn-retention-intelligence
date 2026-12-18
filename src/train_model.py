
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_customer_churn.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


def prepare_data(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # Identify categorical and numerical columns
    categorical_features = [
        column for column in X.columns
        if pd.api.types.is_string_dtype(X[column].dtype)
    ]

    numerical_features = [
        column for column in X.columns
        if column not in categorical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    return X, y, preprocessor


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"\n--- {name} Calibrated Results ---")

    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions), 4))
    print("Recall:", round(recall_score(y_test, predictions), 4))
    print("F1 Score:", round(f1_score(y_test, predictions), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Stay", "Churn"]
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))


def main():
    df = load_data()

    X, y, preprocessor = prepare_data(df)

    # Keep a separate test dataset for final evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Cross-validation configuration
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )
    }

    results = {}

    print("\n======================================")
    print(" CUSTOMER360 - MODEL TRAINING")
    print("======================================")

    # Compare models using training data only
    for name, algorithm in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", algorithm)
            ]
        )

        print(f"\nCross-validating {name}...")

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1
        )

        mean_score = cv_scores.mean()

        print("CV ROC-AUC scores:", cv_scores.round(4))
        print("Mean CV ROC-AUC:", round(mean_score, 4))

        results[name] = {
            "pipeline": pipeline,
            "cv_roc_auc": mean_score
        }

    # Select the best model using cross-validation
    best_model_name = max(
        results,
        key=lambda name: results[name]["cv_roc_auc"]
    )

    best_pipeline = results[best_model_name]["pipeline"]

    print("\nSelected model:", best_model_name)

    # Calibrate predicted probabilities using sigmoid calibration
    print("\nCalibrating selected model...")

    calibrated_model = CalibratedClassifierCV(
        estimator=best_pipeline,
        method="sigmoid",
        cv=cv
    )

    calibrated_model.fit(X_train, y_train)

    # Evaluate only once on the separate test dataset
    print("\n======================================")
    print(" CUSTOMER360 - FINAL TEST EVALUATION")
    print("======================================")

    evaluate_model(
        best_model_name,
        calibrated_model,
        X_test,
        y_test
    )

    # Save calibrated model
    model_path = MODEL_DIR / "best_churn_model.joblib"

    joblib.dump(calibrated_model, model_path)

    print("\n======================================")
    print(" TRAINING COMPLETED")
    print("======================================")

    print("\nModel comparison:")

    for name, result in results.items():
        print(
            name,
            "Mean CV ROC-AUC:",
            round(result["cv_roc_auc"], 4)
        )

    print("\nBest model:", best_model_name)
    print("Calibrated model saved successfully!")
    print("Saved location:", model_path)


if __name__ == "__main__":
    main()
