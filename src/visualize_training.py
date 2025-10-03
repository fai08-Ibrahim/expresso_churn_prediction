import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


colors = ["#007CF3", "#1DB0D4"]

sns.set_theme(style="whitegrid", context="notebook", palette=colors)


FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def save_figure(fig, name: str):
    path = os.path.join(FIGURES_DIR, f"{name}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"[Saved] {path}")


def _results_dict_to_df(results: dict, rename_ds_suffix: bool = True) -> pd.DataFrame:
    """
    Convert your results dict {name: {'test_accuracy': float, ...}} to a tidy DataFrame.
    If rename_ds_suffix=True, strip ' (DS)' so models align across runs.
    """
    rows = []
    for name, info in results.items():
        mname = name.replace(" (DS)", "") if rename_ds_suffix else name
        rows.append(
            {"model": mname, **{k: v for k, v in info.items() if not hasattr(v, "fit")}}
        )
    df = pd.DataFrame(rows)
    if "test_accuracy" not in df.columns:
        # fall back to any 'accuracy' key
        for c in ["accuracy", "acc"]:
            if c in df.columns:
                df = df.rename(columns={c: "test_accuracy"})
                break
    return df


def plot_accuracy_leaderboard(
    results: dict,
    title: str = "Model Accuracy (Test Set)",
    save_name: str = "plot_accuracy_leaderboard",
):
    """
    Bar chart of test accuracy for a single run (e.g., unbalanced OR downsampled).
    """
    df = _results_dict_to_df(results, rename_ds_suffix=False)
    if "test_accuracy" not in df.columns:
        raise ValueError("No 'test_accuracy' found in results dict.")

    df = df.sort_values("test_accuracy", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="model", y="test_accuracy", color=colors[0], ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=3)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_figure(fig, save_name)
    plt.show()
    plt.close(fig)


def plot_accuracy_comparison(
    results_unbal: dict,
    results_ds: dict,
    title: str = "Accuracy: Unbalanced vs Downsampled",
    save_name: str = "plot_accuracy_comparison",
):
    """
    Side-by-side bars comparing test accuracy for Unbalanced vs Downsampled training.
    """
    df_u = _results_dict_to_df(results_unbal)  # strip DS suffix to align names
    df_d = _results_dict_to_df(results_ds)  # strip DS suffix to align names
    if "test_accuracy" not in df_u.columns or "test_accuracy" not in df_d.columns:
        raise ValueError("Missing 'test_accuracy' in one of the results dicts.")

    df_u = df_u[["model", "test_accuracy"]].rename(
        columns={"test_accuracy": "Unbalanced"}
    )
    df_d = df_d[["model", "test_accuracy"]].rename(
        columns={"test_accuracy": "Downsampled"}
    )

    merged = pd.merge(df_u, df_d, on="model", how="outer").fillna(np.nan)
    melted = merged.melt(
        id_vars="model",
        value_vars=["Unbalanced", "Downsampled"],
        var_name="Setting",
        value_name="Accuracy",
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=melted, x="model", y="Accuracy", hue="Setting", palette=colors, ax=ax
    )
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", padding=3)
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="")
    plt.tight_layout()
    save_figure(fig, save_name)
    plt.show()
    plt.close(fig)


def plot_roc_curves(results: dict, X_test, y_test, save_name: str = "plot_roc_curves"):
    """
    Plot ROC curves for models that implement predict_proba.
    Skips models without probability output.
    """
    from sklearn.metrics import roc_curve, auc

    fig, ax = plt.subplots(figsize=(8, 7))

    # build color cycle
    palette = sns.color_palette([colors[0], colors[1]] + sns.color_palette("Blues", 6))
    color_idx = 0

    any_plotted = False
    for name, info in results.items():
        model = info.get("model", None)
        if model is None or not hasattr(model, "predict_proba"):
            continue
        try:
            proba = model.predict_proba(X_test)[:, 1]
        except Exception:
            # try decision_function
            if hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
                # min-max scale to [0,1] for AUC consistency
                smin, smax = np.min(scores), np.max(scores)
                proba = (scores - smin) / (smax - smin + 1e-9)
            else:
                continue

        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        label = f"{name} (AUC={roc_auc:.3f})"
        ax.plot(fpr, tpr, lw=2, label=label, color=palette[color_idx % len(palette)])
        color_idx += 1
        any_plotted = True

    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.2, color="#777", label="Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Test Set)")
    ax.legend(loc="lower right", fontsize=9)
    plt.show()
    plt.tight_layout()

    if any_plotted:
        save_figure(fig, save_name)
    else:
        print("No models with probability outputs to plot.")
    plt.close(fig)
