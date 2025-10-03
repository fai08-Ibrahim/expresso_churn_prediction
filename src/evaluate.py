from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score


def _score_vector(model, X):
    """
    Return a 1D score vector for ROC AUC:
    - prefer predict_proba[:, 1]
    - fallback to decision_function (acceptable for roc_auc_score)
    - otherwise None (AUC will be NaN)
    """
    # predict_proba preferred
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if isinstance(proba, np.ndarray) and proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]

    # fallback
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        # ensure 1D vector
        if isinstance(scores, np.ndarray):
            return scores.ravel()

    return None


def evaluate_models(
    results: Dict[str, Dict[str, Any]], X_test, y_test, verbose: bool = True
) -> pd.DataFrame:
    """
    results: dict from train_* functions: { name: {"model": fitted_model, ...}, ... }
    Returns a DataFrame with Accuracy, Recall, ROC_AUC for each model.
    """
    rows: List[Dict[str, Any]] = []

    for name, payload in results.items():
        model = payload["model"]

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred, pos_label=1)

        # AUC can take probs or decision scores; handle edge cases
        auc_val = np.nan
        scores = _score_vector(model, X_test)
        if scores is not None:
            try:
                # roc_auc_score accepts continuous scores; no need to map to [0,1]
                auc_val = roc_auc_score(y_test, scores)
            except ValueError:
                # Happens if y_test has a single class, etc.
                auc_val = np.nan

        rows.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Recall": rec,
                "ROC_AUC": auc_val,
            }
        )

    df = (
        pd.DataFrame(rows).set_index("Model").sort_values(by="ROC_AUC", ascending=False)
    )

    if verbose:
        print("📈 Evaluation on Test Set\n" + "-" * 35)
        for m, r in df.iterrows():
            print(
                f"{m:<28} | Acc: {r['Accuracy']:.4f}  "
                f"Recall: {r['Recall']:.4f}  ROC AUC: {r['ROC_AUC'] if pd.notna(r['ROC_AUC']) else float('nan'):.4f}"
            )

    return df
