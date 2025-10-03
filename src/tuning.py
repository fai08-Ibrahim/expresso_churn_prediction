from typing import Dict, Any, Tuple, List
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from xgboost import XGBClassifier


def tune_xgb_with_kbest(
    X_train_ds: pd.DataFrame,
    y_train_ds: pd.Series,
    seed: int = 42,
    scoring: str = "recall",
    n_splits: int = 5,
    param_grid: Dict[str, Any] = None,
    n_jobs: int = -1,
) -> Tuple[Pipeline, Dict[str, Any], float, List[str]]:
    """
    Grid-search XGBoost with SelectKBest(mutual_info_classif) on a downsampled training set.

    Returns:
        best_estimator : fitted Pipeline
        best_params    : dict of best params from CV
        best_score     : best mean CV score (per 'scoring')
        selected_features : list of selected feature names (empty if k='all')
    """
    if param_grid is None:
        param_grid = {
            "select__k": [20, "all"],
            "xgb__n_estimators": [400],
            "xgb__learning_rate": [0.05],
            "xgb__max_depth": [4, 6],
            "xgb__min_child_weight": [1],
            "xgb__subsample": [0.8],
            "xgb__colsample_bytree": [0.8],
            "xgb__reg_lambda": [1.0],
        }

    pipe = Pipeline(
        [
            ("select", SelectKBest(score_func=mutual_info_classif)),
            (
                "xgb",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=n_jobs,
                    scale_pos_weight=1.0,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    gs.fit(X_train_ds, y_train_ds)

    # Selected feature names
    selected_features: List[str] = []
    sel = gs.best_estimator_.named_steps["select"]
    if hasattr(sel, "get_support"):
        sup = sel.get_support()
        if sup is not None and sup is not True:
            selected_features = list(X_train_ds.columns[sup])

    return gs.best_estimator_, gs.best_params_, float(gs.best_score_), selected_features


def train_final_xgb(
    X_train_ds: pd.DataFrame,
    y_train_ds: pd.Series,
    best_params: Dict[str, Any],
    seed: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """
    Build & fit the final XGB pipeline using EXACTLY the tuned params (no defaults).
    Expects keys like:
      - 'select__k'
      - 'xgb__n_estimators', 'xgb__learning_rate', 'xgb__max_depth', etc.
    """
    if not best_params:
        raise ValueError("best_params must be provided (from tune_xgb_with_kbest).")

    pipe = Pipeline(
        [
            (
                "select",
                SelectKBest(score_func=mutual_info_classif, k=best_params["select__k"]),
            ),
            (
                "xgb",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=n_jobs,
                    scale_pos_weight=1.0,
                    n_estimators=best_params["xgb__n_estimators"],
                    learning_rate=best_params["xgb__learning_rate"],
                    max_depth=best_params["xgb__max_depth"],
                    min_child_weight=best_params["xgb__min_child_weight"],
                    subsample=best_params["xgb__subsample"],
                    colsample_bytree=best_params["xgb__colsample_bytree"],
                    reg_lambda=best_params["xgb__reg_lambda"],
                ),
            ),
        ]
    )

    pipe.fit(X_train_ds, y_train_ds)
    return pipe
