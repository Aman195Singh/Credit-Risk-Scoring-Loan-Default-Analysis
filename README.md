# Credit Risk Scoring & Loan Default Analysis

Axlero Data Analytics Internship, Project 2 (Finance & Banking). Predicts loan default risk using statistical feature selection (Chi-Square, ANOVA, WoE & IV), KNN imputation, a tuned XGBoost/LightGBM pipeline, Precision-Recall threshold tuning, and SHAP explainability.

**Author:** Aman Singh
**Dataset:** [Credit Risk Dataset (Kaggle - laotse)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) -> save as `data/raw/credit_risk_dataset.csv`
**Structure:** Cookiecutter Data Science

## Goals & Evaluation Targets

- **Statistical rigor:** Select features with Chi-Square (categorical) and ANOVA (continuous), plus Weight of Evidence (WoE) & Information Value (IV).
- **Model interpretability:** No black box; present feature importance and SHAP summary/force plots.
- **Pipeline automation:** Wrap preprocessing + model in a Scikit-Learn `Pipeline` for inference.
- **Version control:** Steady daily atomic Git commits across all 4 weeks.

## Project Structure

```text
data/
  raw/            original CSV (never modified)
  interim/        audited & KNN-imputed data (Week 1)
  processed/      binned & WoE/IV features for modeling (Week 2)
notebooks/
  1.0-eda-and-audit.ipynb
  2.0-woe-iv-features.ipynb
  3.0-modeling-tuning.ipynb
  4.0-shap-explainability.ipynb
src/
  dataset.py      data loading, outlier handling & KNN imputation
  features.py     Chi-Square, ANOVA, binning & WoE/IV rules
  modeling/
    train.py      Scikit-Learn Pipeline, XGBoost/LightGBM & threshold tuning
    predict.py    inference script for new loan applications
  visualization/
    plots.py      reusable plotting helpers
models/           saved Pipeline (.pkl)
reports/
  figures/        charts, PR curve, SHAP plots & final PDF report
tests/            unit tests
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 4-Week Roadmap

- **Week 1:** Data audit, univariate & bivariate EDA, outlier treatment, KNN imputation (`src/dataset.py`, `1.0-eda-and-audit.ipynb`).
- **Week 2:** Chi-Square & ANOVA tests, WoE & IV calculation, continuous binning (`src/features.py`, `2.0-woe-iv-features.ipynb`).
- **Week 3:** XGBoost / LightGBM inside Scikit-Learn `Pipeline`, GridSearchCV/RandomizedSearchCV, Precision-Recall threshold tuning (`src/modeling/train.py`, `3.0-modeling-tuning.ipynb`).
- **Week 4:** SHAP summary & individual force plots, inference script (`predict.py`), and final executive PDF report in `reports/`.
