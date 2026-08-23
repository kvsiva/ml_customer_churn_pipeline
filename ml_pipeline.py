"""
Practical Machine Learning Pipeline
Use case: Predict whether a telecom customer will churn (Yes/No).

This project follows the 12 stages in the supplied ML Pipeline diagram:
1. Define the problem
2. Collect the data
3. Explore & understand data
4. Preprocess the data
5. Split the data
6. Select & train model
7. Tune hyperparameters
8. Evaluate model
9. Deploy the model
10. Monitor performance
11. Retrain & improve
12. Create real-world impact
"""

from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DATA_FILE = DATA_DIR / "customer_churn.csv"
MODEL_FILE = MODEL_DIR / "churn_model.joblib"


# ---------------------------------------------------------------------------
# 1. DEFINE THE PROBLEM
# ---------------------------------------------------------------------------
# Business goal:
# Predict whether a customer will churn so the business can proactively retain
# high-risk customers.
#
# Target: Churn (0 = No, 1 = Yes)
# Success metrics: Recall, F1, ROC-AUC and business retention impact.


# ---------------------------------------------------------------------------
# 2. COLLECT THE DATA
# ---------------------------------------------------------------------------
def generate_customer_data(n=3000, seed=42):
    """
    Creates a realistic demo customer dataset.
    In production, replace this function with a database/API/CSV ingestion job.
    """
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 75, n)
    tenure = rng.integers(1, 73, n)
    monthly_charges = np.round(rng.normal(75, 25, n).clip(20, 150), 2)
    support_calls = rng.poisson(2.0, n).clip(0, 10)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        n,
        p=[0.55, 0.25, 0.20]
    )
    internet = rng.choice(["DSL", "Fiber", "No"], n, p=[0.35, 0.50, 0.15])
    payment = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer"],
        n,
        p=[0.45, 0.30, 0.25]
    )
    senior = (age >= 60).astype(int)

    # Create a realistic churn probability.
    logit = (
        -2.4
        + 1.25 * (contract == "Month-to-month")
        + 0.45 * (internet == "Fiber")
        + 0.22 * support_calls
        + 0.018 * (monthly_charges - 70)
        - 0.025 * tenure
        + 0.35 * senior
        + 0.35 * (payment == "Electronic check")
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    df = pd.DataFrame({
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "support_calls": support_calls,
        "senior_customer": senior,
        "contract": contract,
        "internet_service": internet,
        "payment_method": payment,
        "churn": churn
    })

    # Introduce missing values deliberately so preprocessing can be demonstrated.
    for column in ["monthly_charges", "support_calls", "contract"]:
        indexes = rng.choice(df.index, size=int(n * 0.03), replace=False)
        df.loc[indexes, column] = np.nan

    return df


def collect_data():
    if DATA_FILE.exists():
        print(f"Loading existing data: {DATA_FILE}")
        return pd.read_csv(DATA_FILE)

    print("No dataset found. Creating a realistic demo dataset...")
    df = generate_customer_data()
    df.to_csv(DATA_FILE, index=False)
    print(f"Dataset saved to: {DATA_FILE}")
    return df


# ---------------------------------------------------------------------------
# 3. EXPLORE & UNDERSTAND THE DATA
# ---------------------------------------------------------------------------
def explore_data(df):
    print("\n" + "=" * 70)
    print("3. EXPLORE & UNDERSTAND DATA")
    print("=" * 70)

    print("\nShape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nTarget distribution:")
    print(df["churn"].value_counts())
    print("\nTarget percentage:")
    print((df["churn"].value_counts(normalize=True) * 100).round(2))

    print("\nNumerical summary:")
    print(df.describe())


# ---------------------------------------------------------------------------
# 4. PREPROCESS THE DATA
# ---------------------------------------------------------------------------
def build_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


# ---------------------------------------------------------------------------
# 5. SPLIT THE DATA
# ---------------------------------------------------------------------------
def split_data(df):
    X = df.drop(columns=["churn"])
    y = df["churn"]

    # First split: 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Second split: temporary 30% -> 15% validation + 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("\n" + "=" * 70)
    print("5. SPLIT THE DATA")
    print("=" * 70)
    print(f"Training   : {len(X_train):4d} rows ({len(X_train)/len(df):.0%})")
    print(f"Validation : {len(X_val):4d} rows ({len(X_val)/len(df):.0%})")
    print(f"Test       : {len(X_test):4d} rows ({len(X_test)/len(df):.0%})")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# 6. SELECT & TRAIN MODEL
# ---------------------------------------------------------------------------
def build_models(preprocessor):
    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=250,
                random_state=42,
                class_weight="balanced"
            ))
        ])
    }
    return models


def validation_metrics(model, X, y):
    prediction = model.predict(X)
    probability = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y, probability)
    }


# ---------------------------------------------------------------------------
# 7. TUNE HYPERPARAMETERS
# ---------------------------------------------------------------------------
def tune_random_forest(preprocessor, X_train, y_train):
    print("\n" + "=" * 70)
    print("7. TUNE HYPERPARAMETERS")
    print("=" * 70)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            random_state=42,
            class_weight="balanced"
        ))
    ])

    parameter_grid = {
        "model__n_estimators": [150, 250],
        "model__max_depth": [None, 8, 15],
        "model__min_samples_split": [2, 5]
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="roc_auc",
        cv=5,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    print("Best parameters:")
    print(search.best_params_)
    print("Best CV ROC-AUC:", round(search.best_score_, 4))

    return search.best_estimator_


# ---------------------------------------------------------------------------
# 8. EVALUATE MODEL
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    print("\n" + "=" * 70)
    print("8. EVALUATE MODEL")
    print("=" * 70)

    prediction = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1": f1_score(y_test, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability)
    }

    for name, value in metrics.items():
        print(f"{name.upper():10s}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, prediction))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        prediction,
        target_names=["Will Stay", "Will Churn"],
        zero_division=0
    ))

    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


# ---------------------------------------------------------------------------
# 9. DEPLOY THE MODEL
# ---------------------------------------------------------------------------
def save_model(model):
    joblib.dump(model, MODEL_FILE)
    print("\n" + "=" * 70)
    print("9. DEPLOY THE MODEL")
    print("=" * 70)
    print(f"Model saved to: {MODEL_FILE}")
    print("The FastAPI service in api.py can load this model.")


# ---------------------------------------------------------------------------
# 10. MONITOR PERFORMANCE
# ---------------------------------------------------------------------------
def monitor_model(model, X_reference, X_new, y_new=None):
    """
    Simple production monitoring example:
    - data drift: compare missingness and numeric averages
    - latency: can be measured in the API layer
    - performance: calculated when actual labels arrive
    """
    print("\n" + "=" * 70)
    print("10. MONITOR PERFORMANCE")
    print("=" * 70)

    print("Reference rows:", len(X_reference))
    print("New rows      :", len(X_new))

    common_numeric = [
        c for c in X_reference.select_dtypes(include=np.number).columns
        if c in X_new.columns
    ]

    print("\nNumeric distribution changes:")
    for column in common_numeric:
        old_mean = X_reference[column].mean()
        new_mean = X_new[column].mean()

        if pd.notna(old_mean) and old_mean != 0:
            change = abs(new_mean - old_mean) / abs(old_mean)
            print(f"{column:20s}: {change:.2%} mean change")

    if y_new is not None:
        metrics = validation_metrics(model, X_new, y_new)
        print("\nNew production-label performance:")
        for key, value in metrics.items():
            print(f"{key.upper():10s}: {value:.4f}")


# ---------------------------------------------------------------------------
# 11. RETRAIN & IMPROVE
# ---------------------------------------------------------------------------
def retrain_model(df):
    """
    Retrain using newly collected labelled data.
    In production, run this on a schedule or when drift/performance thresholds
    are exceeded.
    """
    X = df.drop(columns=["churn"])
    y = df["churn"]

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    improved_model = tune_random_forest(preprocessor, X, y)
    joblib.dump(improved_model, MODEL_FILE)

    print("\n11. RETRAIN & IMPROVE")
    print("Model retrained with latest labelled data.")
    print(f"Updated model: {MODEL_FILE}")

    return improved_model


# ---------------------------------------------------------------------------
# 12. CREATE REAL-WORLD IMPACT
# ---------------------------------------------------------------------------
def create_business_action(model):
    print("\n" + "=" * 70)
    print("12. CREATE REAL-WORLD IMPACT")
    print("=" * 70)

    sample_customer = pd.DataFrame([{
        "age": 34,
        "tenure_months": 8,
        "monthly_charges": 110,
        "support_calls": 5,
        "senior_customer": 0,
        "contract": "Month-to-month",
        "internet_service": "Fiber",
        "payment_method": "Electronic check"
    }])

    churn_probability = model.predict_proba(sample_customer)[0, 1]
    prediction = int(churn_probability >= 0.50)

    print(f"Churn probability: {churn_probability:.2%}")
    print(f"Prediction       : {'CHURN' if prediction else 'STAY'}")

    if prediction == 1:
        print("Business action  : Trigger retention offer / call / support follow-up.")
    else:
        print("Business action  : Continue normal customer engagement.")

    return sample_customer, churn_probability, prediction


def main():
    # 1 + 2: Define and collect
    df = collect_data()

    # 3: Explore
    explore_data(df)

    # 4: Preprocess configuration
    X = df.drop(columns=["churn"])
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features
    )

    print("\n" + "=" * 70)
    print("4. PREPROCESS THE DATA")
    print("=" * 70)
    print("Numeric features   :", numeric_features)
    print("Categorical features:", categorical_features)
    print("Missing values will be imputed.")
    print("Categorical values will be one-hot encoded.")
    print("Numeric values will be standardized.")

    # 5: Split
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # 6: Train multiple models
    print("\n" + "=" * 70)
    print("6. SELECT & TRAIN MODEL")
    print("=" * 70)

    models = build_models(preprocessor)
    validation_results = {}

    for name, model in models.items():
        print(f"\nTraining: {name}")
        model.fit(X_train, y_train)
        validation_results[name] = validation_metrics(
            model, X_val, y_val
        )
        print(validation_results[name])

    # 7: Tune the strongest tree-based model
    tuned_model = tune_random_forest(
        preprocessor,
        X_train,
        y_train
    )

    print("\nValidation performance of tuned Random Forest:")
    print(validation_metrics(tuned_model, X_val, y_val))

    # 8: Final evaluation on untouched test set
    metrics = evaluate_model(tuned_model, X_test, y_test)

    # 9: Save/deploy
    save_model(tuned_model)

    # 10: Simulate monitoring
    monitor_model(
        tuned_model,
        X_reference=X_train,
        X_new=X_test,
        y_new=y_test
    )

    # 11: Example retraining workflow
    # Uncomment when new labelled production data becomes available:
    # retrained_model = retrain_model(df)

    # 12: Business action
    create_business_action(tuned_model)

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
