from typing import Dict, Tuple, Optional
import warnings
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# Optional deps (LightGBM might not be installed)
try:
    from lightgbm import LGBMClassifier
    _HAS_LGBM = True
except Exception:
    LGBMClassifier = None
    _HAS_LGBM = False

# XGBoost
from xgboost import XGBClassifier

try:
    from imblearn.under_sampling import RandomUnderSampler
    _HAS_IMBLEARN = True
except Exception:
    RandomUnderSampler = None  # type: ignore
    _HAS_IMBLEARN = False
    
# progress bar
try:
    from tqdm import tqdm
    _tqdm = True
except Exception:
    _tqdm = False


# -----------------------------
# Models (NO balancing params)
# -----------------------------
def get_models_unbalanced(seed: int = 42) -> Dict[str, object]:
    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            solver="liblinear",
            max_iter=1000
            # NO class_weight
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=None,
            random_state=seed
            # NO class_weight
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=seed,
            n_jobs=-1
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
            tree_method="hist"
            # NO scale_pos_weight
        ),
    }

    if _HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1
            # NO class_weight
        )
    else:
        warnings.warn(
            "LightGBM not installed; skipping LightGBM for the unbalanced experiment.",
            RuntimeWarning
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
    verbose: bool = True
) -> Dict[str, Dict[str, object]]:
    """
    Fit all 5 models on the original (unbalanced) data and report accuracy.
    Returns a dict with fitted models and metrics.
    """
    models = get_models_unbalanced(seed=seed)
    results: Dict[str, Dict[str, object]] = {}

    iterator = models.items()
    if _tqdm:
        iterator = tqdm(models.items(), desc="Training (unbalanced)", total=len(models))

    for name, model in iterator:
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        results[name] = {"model": model, "test_accuracy": float(acc)}
        if verbose:
            msg = f"{name}: Trained | Test Accuracy = {acc:.4f}"
            if _tqdm:
                # tqdm.write so it plays nice with the bar
                from tqdm import tqdm as _t
                _t.write(msg)
            else:
                print(msg)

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
            max_iter=1000
            # NO class_weight
        ),
        "Decision Tree (DS)": DecisionTreeClassifier(
            max_depth=None,
            random_state=seed
            # NO class_weight
        ),
        "Random Forest (DS)": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=seed,
            n_jobs=-1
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
            tree_method="hist"
        ),
    }

    # Add LightGBM if available
    try:
        from lightgbm import LGBMClassifier  # local import to avoid hard dependency
        models_ds["LightGBM (DS)"] = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1
            # NO class_weight
        )
    except Exception:
        import warnings
        warnings.warn("LightGBM not installed; skipping LightGBM (DS).", RuntimeWarning)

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
    verbose: bool = True
):
    """
    Down-sample the training set to balance classes (ratio = sampling_strategy),
    train the same 5 models WITHOUT any balancing params, evaluate on the original test.
    Returns dict: { model_name: {"model": fitted_model, "test_accuracy": float} }
    """
    if not _HAS_IMBLEARN:
        raise ImportError(
            "imblearn is required for downsampling but not installed. "
            "Install with: pip install imbalanced-learn"
        )

    # 1) Downsample TRAIN only
    rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=seed)
    X_train_ds, y_train_ds = rus.fit_resample(X_train, y_train)

    if verbose:
        counts = y_train_ds.value_counts().to_dict()
        print(f"After downsampling: {counts}")

    # 2) Models (DS)
    models = get_models_downsampled(seed=seed)

    # 3) Train & Eval (same style as unbalanced)
    results = {}
    iterator = models.items()
    if '_tqdm' in globals() and _tqdm:
        from tqdm import tqdm
        iterator = tqdm(models.items(), desc="Training (downsampled)", total=len(models))

    for name, model in iterator:
        model.fit(X_train_ds, y_train_ds)
        acc = model.score(X_test, y_test)
        results[name] = {"model": model, "test_accuracy": float(acc)}
        if verbose:
            msg = f"{name}: Trained Successfully | Test Accuracy = {acc:.4f}"
            if '_tqdm' in globals() and _tqdm:
                from tqdm import tqdm as _t
                _t.write(msg)
            else:
                print(msg)

    return results
