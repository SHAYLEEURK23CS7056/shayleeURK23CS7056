
# AI-assisted (ChatGPT), checked by me.

import sys
import json
from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from prep import load_raw, clean_customers


# Numerical columns
NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

# Categorical columns
CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


# Split data into training and testing sets

def split_data(df, features=FEATURES):

    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# AI-assisted (ChatGPT), checked by me.

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    # Process numerical columns
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Process categorical columns
    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both preprocessing pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical)
    ])

    # Final pipeline
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


# AI-assisted (ChatGPT), checked by me.

def evaluate(pipe, X_test, y_test):

    pred = pipe.predict(X_test)

    return {
        "accuracy": round(
            accuracy_score(y_test, pred), 3
        ),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }


# AI-assisted (ChatGPT), checked by me.

def train_models(X_train, y_train, X_test, y_test):

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    trained_models = {}

    for name, model in models.items():

        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results[name] = evaluate(pipe, X_test, y_test)
        trained_models[name] = pipe

    return results, trained_models


# AI-assisted (ChatGPT), checked by me.

def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group, part in data.groupby("group", sort=True):

        actual_churn = part["actual"].sum()

        if actual_churn == 0:
            recall = 0.0
        else:
            recall = (
                ((part["actual"] == 1) &
                 (part["predicted"] == 1)).sum()
                / actual_churn
            )

        rows.append({
            "group": group,
            "customers": len(part),
            "actual_churn_pct": round(
                part["actual"].mean() * 100, 1
            ),
            "predicted_churn_pct": round(
                part["predicted"].mean() * 100, 1
            ),
            "recall": round(recall, 3)
        })

    return pd.DataFrame(rows).set_index("group")


# AI-assisted (ChatGPT), checked by me.

def cross_validation_score(X_train, y_train):

    model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    return scores.mean(), scores.std()


# AI-assisted (ChatGPT), checked by me.

def leakage_experiment(df):

    leak_features = FEATURES + ["final_bill_raised"]

    X_train, X_test, y_train, y_test = split_data(
        df, features=leak_features
    )

    pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    pipe.fit(X_train, y_train)

    return evaluate(pipe, X_test, y_test)


# AI-assisted (ChatGPT), checked by me.

def main(argv=None):

    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/customers.csv"

    raw = load_raw(path)
    df = clean_customers(raw)

    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Train rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")

    # Train four models
    results, trained_models = train_models(
        X_train, y_train, X_test, y_test
    )

    # Print model results
    for name, metrics in results.items():
        print(name, metrics)

    # Cross-validation
    mean_score, std_score = cross_validation_score(
        X_train, y_train
    )

    print(
        f"5-fold CV F1: {mean_score:.3f} "
        f"+/- {std_score:.3f}"
    )

    # Fairness report
    balanced_model = trained_models["logistic_balanced"]
    predictions = balanced_model.predict(X_test)

    fairness = group_report(
        y_test,
        predictions,
        df.loc[X_test.index, "area_type"]
    )

    print("\nFairness Report:")
    print(fairness)

    # Leakage experiment
    leakage = leakage_experiment(df)

    results["leakage"] = leakage

    print("\nLeakage Experiment:")
    print("leakage", leakage)

    # Save all five model results
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)

    with open(out_dir / "metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    return 0


if __name__ == "__main__":
    sys.exit(main())
