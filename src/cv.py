import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import make_scorer, recall_score
from tqdm import tqdm

from src.train_model import get_models_downsampled


def evaluate_cv_models(
    X, y, seed: int = 42, n_splits: int = 5, verbose: bool = True
) -> pd.DataFrame:
    """
    Run stratified k-fold CV on the downsampled (balanced) training set
    using default model hyperparameters.
    Metrics: Accuracy, Recall, ROC AUC.
    """
    models = get_models_downsampled(seed=seed)  # same DS models with default params
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    rows = []

    for name, model in tqdm(models.items(), desc="Cross-Validation", total=len(models)):
        # cross_val_score only allows one metric at a time -> loop manually
        acc_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
        rec_scores = cross_val_score(
            model, X, y, cv=cv, scoring=make_scorer(recall_score), n_jobs=-1
        )
        try:
            auc_scores = cross_val_score(
                model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1
            )
        except ValueError:
            auc_scores = np.full(
                n_splits, np.nan
            )  # if model doesn't support predict_proba

        rows.append(
            {
                "Model": name,
                "CV_Accuracy": np.mean(acc_scores),
                "CV_Recall": np.mean(rec_scores),
                "CV_ROC_AUC": np.nanmean(auc_scores),
            }
        )

        if verbose:
            print(
                f"{name:<25} | Acc: {np.mean(acc_scores):.4f} "
                f"Recall: {np.mean(rec_scores):.4f} "
                f"ROC AUC: {np.nanmean(auc_scores):.4f}"
            )

    return pd.DataFrame(rows).set_index("Model")
