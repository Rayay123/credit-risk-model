from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "lendingclub_2015_sample.csv"
OUTPUT_DIR = ROOT / "outputs"
DOCS_DATA_DIR = ROOT / "docs" / "data"

NUMERIC_FEATURES = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
]

CATEGORICAL_FEATURES = [
    "term",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "application_type",
]

MATURE_STATUSES = {"Fully Paid": 0, "Charged Off": 1}


def load_data() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Missing {RAW_FILE}. Follow the download instructions in data/README.md."
        )

    use_columns = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + ["issue_d", "loan_status", "grade"]
    )
    loans = pd.read_csv(RAW_FILE, usecols=use_columns, low_memory=False)
    loans = loans[loans["loan_status"].isin(MATURE_STATUSES)].copy()
    loans["defaulted"] = loans["loan_status"].map(MATURE_STATUSES).astype(int)
    loans["issue_date"] = pd.to_datetime(loans["issue_d"], format="%b-%Y")
    return loans.sort_values("issue_date")


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def make_models() -> dict[str, Pipeline]:
    return {
        "Logistic regression": Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1500,
                        random_state=106,
                    ),
                ),
            ]
        ),
        "Random forest": Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=350,
                        min_samples_leaf=8,
                        n_jobs=-1,
                        random_state=106,
                    ),
                ),
            ]
        ),
    }


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    candidates = np.linspace(0.10, 0.75, 131)
    scores = [f1_score(y_true, probabilities >= value) for value in candidates]
    return float(candidates[int(np.argmax(scores))])


def model_metrics(
    model: Pipeline,
    x: pd.DataFrame,
    y: pd.Series,
    threshold: float,
) -> dict[str, float | int | list[list[int]]]:
    probabilities = model.predict_proba(x)[:, 1]
    predictions = probabilities >= threshold
    return {
        "roc_auc": round(float(roc_auc_score(y, probabilities)), 3),
        "average_precision": round(float(average_precision_score(y, probabilities)), 3),
        "precision": round(float(precision_score(y, predictions)), 3),
        "recall": round(float(recall_score(y, predictions)), 3),
        "f1": round(float(f1_score(y, predictions)), 3),
        "threshold": round(threshold, 3),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
    }


def logistic_coefficients(model: Pipeline) -> list[dict[str, float | str]]:
    names = model.named_steps["prep"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_[0]
    rows = [
        {
            "feature": name.replace("numeric__", "").replace("categorical__", ""),
            "coefficient": round(float(value), 3),
            "absolute": abs(float(value)),
        }
        for name, value in zip(names, coefficients, strict=True)
    ]
    rows.sort(key=lambda row: row["absolute"], reverse=True)
    return [{"feature": row["feature"], "coefficient": row["coefficient"]} for row in rows[:12]]


def main() -> None:
    loans = load_data()
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    train = loans[loans["issue_date"] < "2015-09-01"]
    validation = loans[
        (loans["issue_date"] >= "2015-09-01")
        & (loans["issue_date"] < "2015-10-01")
    ]
    test = loans[loans["issue_date"] >= "2015-10-01"]

    models = make_models()
    comparison = []
    thresholds: dict[str, float] = {}

    for name, model in models.items():
        model.fit(train[features], train["defaulted"])
        validation_probabilities = model.predict_proba(validation[features])[:, 1]
        threshold = choose_threshold(validation["defaulted"], validation_probabilities)
        thresholds[name] = threshold
        metrics = model_metrics(model, test[features], test["defaulted"], threshold)
        comparison.append({"model": name, **metrics})

    comparison.sort(key=lambda row: row["roc_auc"], reverse=True)
    best_name = comparison[0]["model"]
    best_model = models[best_name]
    best_threshold = thresholds[best_name]
    test_probabilities = best_model.predict_proba(test[features])[:, 1]

    observed, predicted = calibration_curve(
        test["defaulted"], test_probabilities, n_bins=8, strategy="quantile"
    )

    grade_risk = (
        test.assign(predicted_risk=test_probabilities)
        .groupby("grade", observed=True)
        .agg(
            loans=("defaulted", "size"),
            observed_default_rate=("defaulted", "mean"),
            predicted_default_rate=("predicted_risk", "mean"),
        )
        .reset_index()
        .sort_values("grade")
    )

    results = {
        "dataset": {
            "mature_loans": int(len(loans)),
            "train_loans": int(len(train)),
            "validation_loans": int(len(validation)),
            "test_loans": int(len(test)),
            "overall_default_rate": round(float(loans["defaulted"].mean()), 3),
            "test_default_rate": round(float(test["defaulted"].mean()), 3),
        },
        "split": {
            "train": "January-August 2015",
            "validation": "September 2015",
            "test": "October-December 2015",
        },
        "best_model": best_name,
        "models": comparison,
        "calibration": [
            {"predicted": round(float(x), 3), "observed": round(float(y), 3)}
            for x, y in zip(predicted, observed, strict=True)
        ],
        "grade_risk": [
            {
                "grade": row.grade,
                "loans": int(row.loans),
                "observed": round(float(row.observed_default_rate), 3),
                "predicted": round(float(row.predicted_default_rate), 3),
            }
            for row in grade_risk.itertuples()
        ],
        "top_logistic_features": logistic_coefficients(models["Logistic regression"]),
        "notes": [
            "Only Fully Paid and Charged Off loans are used because their outcomes are complete.",
            "Payment history, recoveries, remaining principal, and other post-origination fields are excluded.",
            "The model is a portfolio demonstration, not a lending decision system.",
        ],
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    (DOCS_DATA_DIR / "results.json").write_text(json.dumps(results, indent=2))
    joblib.dump(
        {"model": best_model, "threshold": best_threshold, "features": features},
        OUTPUT_DIR / "model.joblib",
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

