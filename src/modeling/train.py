"""Model training, tuning, and PR threshold selection (Week 3).

Day 11: baseline XGBoost and LightGBM definitions plus 5-fold stratified CV.
The preprocessing Pipeline is cloned and re-fitted inside every CV fold, so
the imputer and scaler only ever learn from that fold's training rows
(no data leakage).

Run from the project root:  python -m src.modeling.train
"""
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.dataset import clean, load_raw

TARGET = "loan_status"
RANDOM_STATE = 42

NUM_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "high_risk_flag",
]
CAT_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]


def build_preprocessor():
    """Scale then KNN-impute numeric columns; one-hot encode categoricals."""
    num_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("imputer", KNNImputer(n_neighbors=5)),
    ])
    cat_pipe = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])


def get_models(scale_pos_weight=None):
    """Baseline (near-default) XGBoost and LightGBM classifiers.

    `scale_pos_weight` (repaid / defaults) can be passed to up-weight the
    rare default class. Leave it as None for the plain baseline.
    """
    extra = {} if scale_pos_weight is None else {"scale_pos_weight": scale_pos_weight}
    return {
        "XGBoost": XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, **extra
        ),
        "LightGBM": LGBMClassifier(
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **extra
        ),
    }


def cross_validate_models(models, X, y, preprocessor=None, n_splits=5):
    """5-fold stratified CV for each model; returns mean and std of each metric."""
    preprocessor = preprocessor or build_preprocessor()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}
    rows = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", model)])
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
        rows[name] = {
            "roc_auc_mean": scores["test_roc_auc"].mean(),
            "roc_auc_std": scores["test_roc_auc"].std(),
            "pr_auc_mean": scores["test_pr_auc"].mean(),
            "pr_auc_std": scores["test_pr_auc"].std(),
        }
    return pd.DataFrame(rows).T.round(4)


# Day 13: search space for XGBoost ("model__" targets the model step of the Pipeline)
XGB_PARAM_DIST = {
    "model__n_estimators": randint(100, 600),        # number of trees
    "model__max_depth": randint(3, 9),               # depth of each tree
    "model__learning_rate": uniform(0.01, 0.29),     # 0.01 to 0.30
    "model__subsample": uniform(0.6, 0.4),           # 0.6 to 1.0 of rows per tree
    "model__colsample_bytree": uniform(0.6, 0.4),    # 0.6 to 1.0 of columns per tree
    "model__min_child_weight": randint(1, 8),
}


def tune_model(model, param_dist, X, y, preprocessor=None, n_iter=20, n_splits=5):
    """RandomizedSearchCV over the full Pipeline (preprocessing + model).

    The preprocessor is re-fitted inside every fold, so tuning does not leak.
    PR-AUC chooses the winner (default class is rare); ROC-AUC is also logged.
    After searching, the best settings are refitted on all of X, y.
    """
    model = clone(model).set_params(n_jobs=1)  # parallelism happens in the search
    pipe = Pipeline([("prep", preprocessor or build_preprocessor()), ("model", model)])
    search = RandomizedSearchCV(
        pipe,
        param_dist,
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        refit="pr_auc",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return search.fit(X, y)


def best_scores(search):
    """Mean and std of the winning configuration's CV scores."""
    i = search.best_index_
    res = search.cv_results_
    return pd.Series({
        "roc_auc_mean": res["mean_test_roc_auc"][i],
        "roc_auc_std": res["std_test_roc_auc"][i],
        "pr_auc_mean": res["mean_test_pr_auc"][i],
        "pr_auc_std": res["std_test_pr_auc"][i],
    }).round(4)


def load_train_data():
    """Same cleaning and 80/20 stratified split as notebook 3.0 (train part only)."""
    df = clean(load_raw())
    df["high_risk_flag"] = (
        (df["loan_percent_income"] > 0.30) & (df["cb_person_default_on_file"] == "Y")
    ).astype(int)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, y_train


def main():
    X_train, y_train = load_train_data()
    print(f"Train rows: {len(X_train)} | default rate: {y_train.mean():.3f}")
    print(cross_validate_models(get_models(), X_train, y_train))


if __name__ == "__main__":
    main()
