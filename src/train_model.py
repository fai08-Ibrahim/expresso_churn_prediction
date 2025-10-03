from typing import Dict
import warnings
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from imblearn.under_sampling import RandomUnderSampler
from tqdm import tqdm

# -----------------------------
# Models (NO balancing params)
# -----------------------------
def get_models_unbalanced(seed: int = 42) -> Dict[str, object]:
    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            # NO class_weight
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=None,
            random_state=seed,
            # NO class_weight
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=seed,
            n_jobs=-1,
            # NO class_weight
        ),
        "XGBoost": XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            # NO scale_pos_weight
        ),
    }

    models["LightGBM"] = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        # NO class_weight
    )
    return models


# -----------------------------
# Train all (UNBALANCED)
# -----------------------------
def train_all_unbalanced(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Dict[str, object]]:
    """
    Fit all 5 models on the original (unbalanced) data and report accuracy.
    Returns a dict with fitted models and metrics.
    """
    models = get_models_unbalanced(seed=seed)
    results: Dict[str, Dict[str, object]] = {}

    iterator = models.items()
    iterator = tqdm(models.items(), desc="Training (unbalanced)", total=len(models))

    for name, model in iterator:
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        results[name] = {"model": model, "test_accuracy": float(acc)}
        if verbose:
            msg = f"{name}: Trained | Test Accuracy = {acc:.4f}"
            tqdm.write(msg)

    return results


# -----------------------------
# Models for DOWN-SAMPLED training (NO class weights; XGB spw=1.0)
# -----------------------------
def get_models_downsampled(seed: int = 42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    models_ds = {
        "Logistic Regression (DS)": LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            # NO class_weight
        ),
        "Decision Tree (DS)": DecisionTreeClassifier(
            max_depth=None,
            random_state=seed,
            # NO class_weight
        ),
        "Random Forest (DS)": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=seed,
            n_jobs=-1,
            # NO class_weight
        ),
        "XGBoost (DS)": XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
            scale_pos_weight=1.0,
            tree_method="hist",
        ),
    }

    models_ds["LightGBM (DS)"] = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        # NO class_weight
    )
    return models_ds


# -----------------------------
# Train all on DOWN-SAMPLED (balanced) TRAIN; TEST untouched
# -----------------------------
def train_all_downsampled(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int = 42,
    sampling_strategy: float = 1.0,
    verbose: bool = True,
):
    """
    Down-sample the training set to balance classes (ratio = sampling_strategy),
    train the same 5 models WITHOUT any balancing params, evaluate on the original test.
    Returns dict: { model_name: {"model": fitted_model, "test_accuracy": float} }
    """

    # Downsample TRAIN only
    rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=seed)
    X_train_ds, y_train_ds = rus.fit_resample(X_train, y_train)

    if verbose:
        counts = y_train_ds.value_counts().to_dict()
        print(f"After downsampling: {counts}")

    # Models (DS)
    models = get_models_downsampled(seed=seed)

    # Train & Eval (same style as unbalanced)
    results = {}
    iterator = models.items()

    iterator = tqdm(
        models.items(), desc="Training (downsampled)", total=len(models)
    )

    for name, model in iterator:
        model.fit(X_train_ds, y_train_ds)
        acc = model.score(X_test, y_test)
        results[name] = {"model": model, "test_accuracy": float(acc)}
        if verbose:
            msg = f"{name}: Trained Successfully | Test Accuracy = {acc:.4f}"
            tqdm.write(msg)

    return results
