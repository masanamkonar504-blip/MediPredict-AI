import os
import json
import joblib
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
    f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
os.makedirs("models", exist_ok=True)
datasets = {
    "Heart Disease": 45,
    "Diabetes": 529,
    "Breast Cancer": 17
}
algorithms = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "SVM": SVC(probability=True),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42
    )
}
def prepare_target(y, disease):
    y = y.iloc[:, 0]
    if disease == "Heart Disease":
        numeric_y = pd.to_numeric(y, errors="coerce")
        return numeric_y.gt(0).where(numeric_y.notna())
    values = y.astype(str).str.strip().str.lower()
    positive_values = {
        "positive", "yes", "1", "true",
        "tested_positive", "m"
    }
    negative_values = {
        "negative", "no", "0", "false",
        "tested_negative", "b"
    }
    unique_values = set(values.dropna().unique())
    if not unique_values.issubset(
        positive_values | negative_values
    ):
        raise ValueError(
            f"Unexpected target labels for {disease}: {unique_values}"
        )
    return values.map(
        lambda x: 1 if x in positive_values else 0
    )
    y = y.iloc[:, 0]
    if disease == "Heart Disease":
        return (pd.to_numeric(y, errors="coerce") > 0).astype(int)
    values = y.astype(str).str.strip().str.lower()
    positive_values = {
    "positive", "yes", "1", "true",
    "tested_positive", "m", "4"
    }
    negative_values = {
    "negative", "no", "0", "false",
    "tested_negative", "b", "2"
    }
    negative_values = {
        "negative", "no", "0", "false", "tested_negative", "b"
    }
    unique_values = set(values.dropna().unique())
    if unique_values.issubset(positive_values | negative_values):
        return values.map(
            lambda x: 1 if x in positive_values else 0
        )
    raise ValueError(
        f"Unexpected target labels for {disease}: {unique_values}"
    )
results = []
for disease, dataset_id in datasets.items():
    print("\n" + "=" * 50)
    print("Training:", disease)
    print("=" * 50)
    dataset = fetch_ucirepo(id=dataset_id)
    X = dataset.data.features.copy()
    y = prepare_target(dataset.data.targets, disease)
    valid = y.notna()
    X = X.loc[valid].copy()
    y = y.loc[valid]
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()
    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    for model_name, algorithm in algorithms.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", algorithm)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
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
        model_filename = (
            f"models/{disease.lower().replace(' ', '_')}_"
            f"{model_name.lower().replace(' ', '_')}.joblib"
        )
        joblib.dump(pipeline, model_filename)
        results.append({
            "Disease": disease,
            "Algorithm": model_name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4)
        })
        print(
            f"{model_name}: "
            f"Accuracy = {accuracy:.4f}"
        )
results_df = pd.DataFrame(results)
results_df.to_csv("model_results.csv", index=False)
print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))
print("\nAll models trained and saved successfully!")
