"""Feature engineering helpers: continuous binning (Day 6).

Edges are learned with fit_bin_edges() on TRAINING data only, then reused
with apply_bins() on any data. This keeps test information out of the bins
(no data leakage).
"""
import numpy as np
import pandas as pd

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
        df[f"{col}_bin"] = pd.cut(df[col], bins=edges, include_lowest=True).astype(str)
    return df


def check_bins(df, bin_col, target="loan_status", min_share=0.05):
    """Summarise one binned column: size, default rate, and warning flags.

    A bin is flagged if it holds under `min_share` of rows or if it has no
    defaults or no repayments (WoE would be infinite there).
    """
    table = df.groupby(bin_col)[target].agg(rows="count", defaults="sum")
    table["share"] = table["rows"] / len(df)
    table["default_rate"] = table["defaults"] / table["rows"]
    table["flag"] = (
        (table["share"] < min_share)
        | (table["defaults"] == 0)
        | (table["defaults"] == table["rows"])
    )
    return table.round(3)
