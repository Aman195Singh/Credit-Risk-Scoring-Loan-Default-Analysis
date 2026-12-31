"""Feature engineering helpers: continuous binning (Day 6).

Edges are learned with fit_bin_edges() on TRAINING data only, then reused
with apply_bins() on any data. This keeps test information out of the bins
(no data leakage).
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "credit_risk_imputed.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "credit_risk_features.csv"
TARGET = "loan_status"

# Columns to bin and the number of quantile bins for each
DEFAULT_BINS = {
    "person_age": 5,
    "person_income": 5,
    "loan_percent_income": 5,
    "loan_int_rate": 5,
    "person_emp_length": 5,
}


def make_edges(series, n_bins=5, edges=None):
    """Return bin edges for one column.

    If `edges` is given (fixed, business-driven cut points) they are used.
    Otherwise quantile edges give roughly equal rows per bin. The outer
    edges are -inf/+inf so unseen values still land in a bin.
    """
    if edges is None:
        quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
        edges = series.quantile(quantiles).tolist()
    inner = sorted(set(float(e) for e in edges))  # drop duplicate cut points
    return [-np.inf] + inner + [np.inf]


def fit_bin_edges(df, bins=None, fixed_edges=None):
    """Learn edges for every column in `bins` (dict: column -> n_bins).

    `fixed_edges` (dict: column -> list) overrides quantile edges per column.
    """
    bins = bins or DEFAULT_BINS
    fixed_edges = fixed_edges or {}
    return {
        col: make_edges(df[col], n_bins, fixed_edges.get(col))
        for col, n_bins in bins.items()
    }


def apply_bins(df, edge_map):
    """Add a '<column>_bin' column for each entry in `edge_map`."""
    df = df.copy()
    for col, edges in edge_map.items():
        binned = pd.cut(df[col], bins=edges, include_lowest=True)
        # keep bins as ordered categories so tables and plots stay in order
        df[f"{col}_bin"] = binned.cat.rename_categories(str)
    return df


def check_bins(df, bin_col, target="loan_status", min_share=0.05):
    """Summarise one binned column: size, default rate, and warning flags.

    A bin is flagged if it holds under `min_share` of rows or if it has no
    defaults or no repayments (WoE would be infinite there).
    """
    table = df.groupby(bin_col, observed=True)[target].agg(rows="count", defaults="sum")
    table["share"] = table["rows"] / len(df)
    table["default_rate"] = table["defaults"] / table["rows"]
    table["flag"] = (
        (table["share"] < min_share)
        | (table["defaults"] == 0)
        | (table["defaults"] == table["rows"])
    )
    return table.round(3)


def woe_table(df, feature, target="loan_status", smoothing=0.5):
    """Weight of Evidence (WoE) and Information Value (IV) for one feature.

    Per category: WoE = ln(share of all repaid loans / share of all defaults).
    Positive WoE = safer group, negative = riskier group.
    `smoothing` is added to each count so empty groups do not give infinity.
    """
    counts = df.groupby(feature, observed=True)[target].agg(total="count", bad="sum")
    counts["good"] = counts["total"] - counts["bad"]
    good = counts["good"] + smoothing
    bad = counts["bad"] + smoothing
    counts["dist_good"] = good / good.sum()
    counts["dist_bad"] = bad / bad.sum()
    counts["woe"] = np.log(counts["dist_good"] / counts["dist_bad"])
    counts["iv"] = (counts["dist_good"] - counts["dist_bad"]) * counts["woe"]
    return counts


def iv_strength(iv):
    """Label a total IV using the project thresholds."""
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    return "strong"


def iv_summary(df, features, target="loan_status"):
    """Total IV for each feature, sorted from strongest to weakest."""
    rows = []
    for feature in features:
        total_iv = woe_table(df, feature, target)["iv"].sum()
        rows.append({"feature": feature, "iv": total_iv,
                     "strength": iv_strength(total_iv)})
    return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)


def apply_woe(df, feature, table):
    """Replace a feature's categories with their WoE values (for modelling)."""
    return df[feature].map(table["woe"])


def build_features(df):
    """Build the final feature table (Day 10).

    Keeps all 11 original features (all passed Chi-Square / ANOVA), adds the
    bin columns and two ratio features, and puts the target last.
    `loan_to_income_check` is skipped because it duplicates loan_percent_income.
    No WoE or other target-based encoding is added here: that is learned on the
    training split only, inside the model pipeline, to avoid leakage.
    """
    df = apply_bins(df, fit_bin_edges(df))
    df["emp_to_age_ratio"] = (df["person_emp_length"] / df["person_age"]).round(4)
    df["high_risk_flag"] = (
        (df["loan_percent_income"] > 0.30) & (df["cb_person_default_on_file"] == "Y")
    ).astype(int)
    columns = [c for c in df.columns if c != TARGET] + [TARGET]
    return df[columns]


def verify_features(df, target=TARGET, max_corr=0.9):
    """Run sanity checks and return {check name: passed}."""
    numeric = df.select_dtypes("number").drop(columns=[target])
    corr_with_target = numeric.corrwith(df[target]).abs()
    return {
        "zero nulls": int(df.isna().sum().sum()) == 0,
        "target is only 0/1": set(df[target].unique()) <= {0, 1},
        "target appears once": list(df.columns).count(target) == 1,
        "no duplicate rows": not df.duplicated().any(),
        f"no feature with |corr| > {max_corr} to target": bool((corr_with_target < max_corr).all()),
    }


def main():
    interim = pd.read_csv(INTERIM_PATH)
    features = build_features(interim)
    checks = verify_features(features)
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    if not all(checks.values()):
        raise SystemExit("Checks failed: file not saved.")
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(PROCESSED_PATH, index=False)
    print(f"Rows: {len(interim)} -> {len(features)}, columns: {features.shape[1]}")
    print(f"Saved: {PROCESSED_PATH}")


if __name__ == "__main__":
    main()
