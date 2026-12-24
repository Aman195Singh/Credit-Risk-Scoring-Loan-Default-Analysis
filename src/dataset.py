"""Data cleaning and imputation for the credit risk dataset.

Rules (from notebooks/1.0-eda-and-audit.ipynb):
1. Drop exact duplicate rows.
2. Treat impossible values as missing: person_age > 90, person_emp_length > 60.
3. Cap person_income at the 99th percentile.
4. Fill all missing numeric values with KNNImputer.

Run from the project root:  python -m src.dataset
"""
from pathlib import Path

import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "credit_risk_dataset.csv"
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "credit_risk_imputed.csv"

MAX_AGE = 90
MAX_EMP_LENGTH = 60
INCOME_CAP_QUANTILE = 0.99
KNN_NEIGHBORS = 5

NUMERIC_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]


def load_raw(path=RAW_PATH):
    """Read the raw CSV. The raw file is never modified."""
    return pd.read_csv(path)


def clean(df):
    """Apply rules 1-3: duplicates, impossible values, income cap."""
    df = df.drop_duplicates().reset_index(drop=True)
    df.loc[df["person_age"] > MAX_AGE, "person_age"] = float("nan")
    df.loc[df["person_emp_length"] > MAX_EMP_LENGTH, "person_emp_length"] = float("nan")
    cap = df["person_income"].quantile(INCOME_CAP_QUANTILE)
    df["person_income"] = df["person_income"].clip(upper=cap)
    return df


def impute_knn(df, n_neighbors=KNN_NEIGHBORS):
    """Rule 4: fill missing numeric values with KNN.

    Columns are standardised first, because KNN uses distances and income
    (tens of thousands) would otherwise dominate small-scale columns.
    """
    df = df.copy()
    scaler = StandardScaler().fit(df[NUMERIC_COLS])
    imputer = KNNImputer(n_neighbors=n_neighbors)
    filled = imputer.fit_transform(scaler.transform(df[NUMERIC_COLS]))
    df[NUMERIC_COLS] = scaler.inverse_transform(filled)
    return df


def main():
    raw = load_raw()
    cleaned = clean(raw)
    imputed = impute_knn(cleaned)

    INTERIM_PATH.parent.mkdir(parents=True, exist_ok=True)
    imputed.to_csv(INTERIM_PATH, index=False)

    dropped = len(raw) - len(imputed)
    print(f"Rows: {len(raw)} -> {len(imputed)} "
          f"(dropped {dropped}, {dropped / len(raw):.2%})")
    print(f"Nulls left: {int(imputed.isna().sum().sum())}")
    print(f"Saved: {INTERIM_PATH}")


if __name__ == "__main__":
    main()
