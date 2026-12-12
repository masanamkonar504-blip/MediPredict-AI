
import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

os.makedirs("models", exist_ok=True)

# UCI dataset IDs
DATASETS = {
    "Heart Disease": 45,
    "Diabetes": 529,
    "Breast Cancer": 17
}


def prepare_target(y, disease):
    """Convert each dataset's target into 0 = negative, 1 = positive."""

    y = y.iloc[:, 0]
    values = y.astype(str).str.strip().str.lower()

    if disease == "Heart Disease":
        numeric_y = pd.to_numeric(y, errors="coerce")
        return numeric_y.gt(0).where(numeric_y.notna())

    if disease == "Diabetes":
        positive = {"positive", "yes", "1", "true", "tested_positive"}
        negative = {"negative", "no", "2", "0", "false", "tested_negative"}

    elif disease == "Breast Cancer":
        positive = {"m", "malignant", "positive", "1", "true"}
        negative = {"b", "benign", "negative", "0", "false"}

    else:
        raise ValueError(f"Unknown disease: {disease}")

    unique_values = set(values.dropna().unique())
    allowed_values = positive | negative

    if not unique_values.issubset(allowed_values):
        raise ValueError(
            f"Unexpected target labels for {disease}: {unique_values}"
        )

    return values.map(lambda value: 1 if value in positive else 0)


def clean_features(X, disease):
    """Clean feature columns and remove irrelevant identifiers."""

    X = X.copy()

    # Remove common identifier columns.
    for column in X.columns:
        if str(column).strip().lower() in {
            "id", "patient_id", "patient id"
        }:
            X = X.drop(columns=[column])

    # Convert question marks into missing values.
    X = X.replace(["?", "NA", "N/A", ""], np.nan)

    # Convert object columns to numeric when possible.
    for column in X.columns:
        if X[column].dtype == "object":
            converted = pd.to_numeric(X[column], errors="coerce")

            if converted.notna().sum() == X[column].notna().sum():
                X[column] = converted

    return X


def build_pipeline(X, classifier):
    """Build preprocessing and machine-learning pipeline."""

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column for column in X.columns
        if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])


def get_algorithms():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ),

        "SVM": SVC(
            probability=True,
            class_weight="balanced",
            random_state=42
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42
        )
    }


def train_disease_model(disease, dataset_id):
    print("\n" + "=" * 60)
    print(f"Training: {disease}")
    print("=" * 60)

    # Download dataset from UCI.
    dataset = fetch_ucirepo(id=dataset_id)

    X = dataset.data.features.copy()
    y = prepare_target(dataset.data.targets, disease)

    X = clean_features(X, disease)

    # Keep only rows with valid target values.
    valid_rows = y.notna()
    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].astype(int)

    # Remove columns that contain no usable values.
    X = X.dropna(axis=1, how="all")

    if X.empty or len(X) == 0:
        raise ValueError(f"No usable data found for {disease}.")

    if y.nunique() != 2:
        raise ValueError(f"{disease} does not have two target classes.")

    if y.value_counts().min() < 2:
        raise ValueError(f"Not enough examples in both classes for {disease}.")

    print("Dataset shape:", X.shape)
    print("Class distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    results = []
    best_model = None
    best_f1 = -1
    best_algorithm = None

    for algorithm_name, classifier in get_algorithms().items():
        print(f"\nTraining {algorithm_name}...")

        model = build_pipeline(X_train, classifier)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        auc = roc_auc_score(y_test, probabilities)

        results.append({
            "Disease": disease,
            "Algorithm": algorithm_name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
            "ROC AUC": round(auc, 4)
        })

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC AUC:   {auc:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_algorithm = algorithm_name

    # Save the best model for this disease.
    disease_folder = os.path.join(
        "models",
        disease.lower().replace(" ", "_")
    )
    os.makedirs(disease_folder, exist_ok=True)

    model_path = os.path.join(disease_folder, "model.joblib")
    joblib.dump(best_model, model_path)

    # Save feature information for the Streamlit website.
    feature_info = []

    for column in X.columns:
        series = X[column]

        if pd.api.types.is_numeric_dtype(series):
            feature_info.append({
                "name": str(column),
                "type": "numeric",
                "default": float(series.median()),
                "minimum": float(series.min()),
                "maximum": float(series.max())
            })
        else:
            categories = sorted(
                series.dropna().astype(str).unique().tolist()
            )

            default = (
                str(series.mode().iloc[0])
                if not series.mode().empty
                else categories[0]
            )

            feature_info.append({
                "name": str(column),
                "type": "categorical",
                "categories": categories,
                "default": default
            })

    metadata = {
        "disease": disease,
        "best_algorithm": best_algorithm,
        "best_f1_score": float(best_f1),
        "features": feature_info
    }

    metadata_path = os.path.join(
        disease_folder,
        "metadata.json"
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nBest algorithm: {best_algorithm}")
    print(f"Saved model: {model_path}")

    return results


def main():
    all_results = []

    for disease, dataset_id in DATASETS.items():
        disease_results = train_disease_model(
            disease,
            dataset_id
        )
        all_results.extend(disease_results)

    results_df = pd.DataFrame(all_results)
    results_df.to_csv("model_results.csv", index=False)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))
    print("\nAll models trained and saved successfully!")


if __name__ == "__main__":
    main()
