# Project 2: 20-Day Daily Work Plan (Aman & Ankit)

**Project:** Finance & Banking – Credit Risk Scoring & Loan Default Analysis
**Dataset:** `data/raw/credit_risk_dataset.csv` (`32,581` rows x `12` cols, missing: `person_emp_length` 895, `loan_int_rate` 3,116)
**Branches:** `aman-singh` (Member 1) | `ankit-singh` (Member 2) -> merge daily/every 2 days via PR into `main`

---

## Week 1 (Days 1-5): Data Auditing & Complex Imputation
**Weekly Review Goal:** Project setup, raw audit, univariate/bivariate EDA, outlier handling, KNN-Imputation, clean `data/interim/` file.

| Day | Aman (Member 1) | Ankit (Member 2) |
|---|---|---|
| **Day 1** | Initialize Git repo, push Cookiecutter structure, `.gitignore`, `requirements.txt` & `README.md` [DONE]| Add `data/raw/credit_risk_dataset.csv`, create `src/visualization/plots.py` with base save/style helpers |
| **Day 2** | Raw data audit in `1.0-eda-and-audit.ipynb`: shape, dtypes, `165` duplicates, missing value counts & % | Target & univariate plots (`loan_status` imbalance 78/22, age, income, loan amount) in `1.1-bivariate-eda.ipynb` |
| **Day 3** | Detect financial outliers (`person_age` > 90, `person_emp_length` > 60) & document rules in `1.0-eda-and-audit.ipynb` | Bivariate plots vs `loan_status` (home ownership, loan intent, loan grade, default history) |
| **Day 4** | Implement cleaning + outlier capping + **KNN-Imputation** (`KNNImputer`) in `src/dataset.py` | Correlation heatmap & numeric boxplots vs `loan_status` in `1.1-bivariate-eda.ipynb` |
| **Day 5** | Run `src/dataset.py`, export `data/interim/credit_risk_imputed.csv` (0 nulls) & verify parity | Compare Mean/Median vs **KNN-Imputation** distributions; save Week 1 charts in `reports/figures/` & PR review |

---

## Week 2 (Days 6-10): Statistical Selection & WoE/IV Feature Engineering
**Weekly Review Goal:** Chi-Square & ANOVA tests, continuous binning, WoE & IV scores, `src/features.py`, finalized `data/processed/` file.

| Day | Aman (Member 1) | Ankit (Member 2) |
|---|---|---|
| **Day 6** | Load interim data in `2.0-woe-iv-features.ipynb`; run **Chi-Square tests** for all categorical columns | Add reusable continuous binning helper (age, income, loan %, interest rate, emp length) in `src/features.py` |
| **Day 7** | Run **ANOVA F-tests** for all continuous columns vs `loan_status`; build p-value summary table | Add **WoE & Information Value (IV)** calculation function to `src/features.py` |
| **Day 8** | Plot Chi-Square / ANOVA ranking chart & document which features pass (`p < 0.05`) | Compute WoE & IV table for all binned & categorical features; check IV strength (`> 0.02` useful, `> 0.1` medium, `> 0.3` strong) |
| **Day 9** | Add engineered ratios (e.g., `loan_to_income_check`, `emp_to_age_ratio`, high-risk flag) & check multicollinearity | Create IV ranking bar chart & WoE trend plots; save to `reports/figures/` |
| **Day 10** | Finalize feature selection notes in `2.0-woe-iv-features.ipynb` & merge Week 2 PR | Run `src/features.py` to export `data/processed/credit_risk_features.csv` & verify zero nulls/leakage |

---

## Week 3 (Days 11-15): Modeling, Scikit-Learn Pipeline & Threshold Tuning
**Weekly Review Goal:** Scikit-Learn `Pipeline`, XGBoost/LightGBM, hyperparameter tuning, Precision-Recall threshold tuning minimizing false negatives, saved model in `models/`.

| Day | Aman (Member 1) | Ankit (Member 2) |
|---|---|---|
| **Day 11** | Build train/test stratified split (80/20) & **Scikit-Learn `Pipeline`** (`ColumnTransformer` + `KNNImputer` + `OneHotEncoder`/`StandardScaler`) | Set up `src/modeling/train.py` with baseline **XGBoost** & **LightGBM** model definitions and 5-fold Stratified CV |
| **Day 12** | Train baseline Logistic Regression inside the Pipeline; log Precision, Recall, F1, ROC-AUC | Train default XGBoost & LightGBM inside the Pipeline; compare CV ROC-AUC & PR-AUC in `3.0-modeling-tuning.ipynb` |
| **Day 13** | Build simulated **business cost matrix** (cost of approving a bad loan [FN] vs rejecting a good loan [FP]) | Run **GridSearchCV / RandomizedSearchCV** hyperparameter tuning on the top gradient boosting model |
| **Day 14** | Plot **Precision-Recall curve** & **Cost vs Threshold curve**; select optimal decision threshold minimizing FN | Save final tuned Pipeline to `models/credit_risk_pipeline.pkl` & write `reports/model_metrics.md` |
| **Day 15** | Build inference script `src/modeling/predict.py` (loads Pipeline + optimal threshold -> risk score + Approved/Review/Reject) | Save confusion matrix (default 0.5 vs tuned threshold) & ROC/PR figures in `reports/figures/`; Week 3 review |

---

## Week 4 (Days 16-20): SHAP Explainability, Tests & Executive PDF Report
**Weekly Review Goal:** SHAP summary + individual force plots, unit tests, PEP-8 cleanup, complete `README.md`, executive PDF report & final presentation.

| Day | Aman (Member 1) | Ankit (Member 2) |
|---|---|---|
| **Day 16** | Set up **SHAP** `TreeExplainer` in `4.0-shap-explainability.ipynb` on tuned Pipeline | Write unit tests `tests/test_dataset.py` (duplicates, outlier caps, KNN output has 0 nulls) |
| **Day 17** | Generate global **SHAP summary (beeswarm) & bar importance** plots; save to `reports/figures/` | Write unit tests `tests/test_features.py` (binning, WoE/IV calculations) & `tests/test_predict.py` |
| **Day 18** | Generate 3 individual **SHAP force / waterfall plots** explaining specific loan rejections & approvals | Pin exact versions in `requirements.txt`, run `flake8 --max-line-length 100 src tests` & fix style issues |
| **Day 19** | Draft non-technical **Executive Report** (`reports/final_executive_report.md`) covering risk drivers, cost savings & SHAP examples | Update `README.md` (final metrics, run order, structure, findings) & build short presentation deck |
| **Day 20** | Export final Executive Report to **PDF** (`reports/Credit_Risk_Executive_Report.pdf`) & verify all 20 daily commits | Run full pipeline end-to-end check + `pytest`, verify GitHub graphs for both members & final submission PR |

---

## Daily Git Rules (Non-Negotiable)
1. **1 small commit minimum every day** from **both** accounts (`aman-singh` and `ankit-singh`).
2. **Clear commit message** explaining what changed (e.g., `Add KNNImputer and outlier caps in src/dataset.py`).
3. **Never touch each other's owned files** in the same day; pull `main` before starting each new day.
4. **Friday = Weekly Review checkpoint** (Days 5, 10, 15, 20): merge all PRs into `main` before review.
