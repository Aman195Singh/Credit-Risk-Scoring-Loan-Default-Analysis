"""Reusable plotting helpers: shared style and figure saving.

Used by every notebook so charts look consistent and land in reports/figures/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

# Project root = two levels above src/visualization/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

PALETTE = {"repaid": "#2E86AB", "default": "#D1495B"}


def set_style():
    """Apply one consistent look to all charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.figsize": (8, 5),
            "figure.dpi": 100,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
        }
    )


def save_fig(fig, name, subdir=None, dpi=150):
    """Save a figure to reports/figures/ (optionally in a subfolder).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    name : str
        File name, e.g. "target_balance.png". ".png" is added if missing.
    subdir : str, optional
        Subfolder inside reports/figures/, e.g. "week1".
    dpi : int
        Resolution of the saved image.

    Returns
    -------
    pathlib.Path
        Full path of the saved file.
    """
    if not name.lower().endswith((".png", ".jpg", ".svg", ".pdf")):
        name += ".png"
    out_dir = FIG_DIR / subdir if subdir else FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
