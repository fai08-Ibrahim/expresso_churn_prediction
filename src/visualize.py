import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def save_figure(fig, name: str):
    """
    Save matplotlib figure in ./figures/ with descriptive name.
    """
    filename = f"{name}.png"
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)


colors = ["#007CF3", "#1DB0D4"]

sns.set_theme(style="whitegrid", context="notebook", palette=colors)
plt.rcParams["figure.dpi"] = 110


def add_bar_labels(ax, fmt="{:.1f}%"):
    for p in ax.patches:
        height = p.get_height()
        if np.isfinite(height):
            ax.annotate(
                fmt.format(100 * height if height <= 1 else height),
                (p.get_x() + p.get_width() / 2, height),
                ha="center",
                va="bottom",
                xytext=(0, 4),
                textcoords="offset points",
            )


def plot_target_distribution(df):
    """
    Plot the distribution of the target variable (CHURN)
    """
    churn_counts = df["CHURN"].value_counts().sort_index()
    labels_map = {0: "No (0)", 1: "Yes (1)"}
    labels = [labels_map.get(i, str(i)) for i in churn_counts.index]
    total = int(churn_counts.sum())

    slice_colors = colors[: len(churn_counts)]

    def autopct_with_counts(pct):
        count = int(round(pct / 100.0 * total))
        return f"{pct:.1f}%\n({count:,})"

    plt.figure(figsize=(10, 8))
    plt.pie(
        churn_counts.values,
        labels=labels,
        autopct=autopct_with_counts,  # show % and counts
        startangle=270,
        counterclock=False,
        colors=slice_colors,
        explode=[0.005] * len(churn_counts),
        wedgeprops=dict(edgecolor="white", linewidth=1),
        textprops=dict(fontsize=12),
    )
    plt.title(
        "Distribution of Churn (Counts & Percentages)\nCHURN: 0 = No, 1 = Yes",
        fontsize=16,
    )
    plt.axis("equal")
    plt.tight_layout()
    save_figure(plt.gcf(), "target_distribution")
    plt.show()


def plot_correlation_matrix(df, numerical_cols):
    """
    Plot correlation matrix for numerical features
    """
    plt.figure(figsize=(12, 8))
    correlation_matrix = df[numerical_cols].corr()

    cmap = sns.light_palette("#007CF3", as_cmap=True)

    sns.heatmap(correlation_matrix, annot=True, cmap=cmap, center=0)
    plt.title("Correlation Matrix of Numerical Features")
    plt.tight_layout()
    save_figure(plt.gcf(), "correlation_matrix")
    plt.show()


def plot_feature_importance(df, target, features):
    """
    Plot feature importance based on correlation with target
    """
    correlations = []
    for feature in features:
        correlation = abs(df[feature].corr(df[target]))
        correlations.append((feature, correlation))

    correlations.sort(key=lambda x: x[1], reverse=True)
    features, importance = zip(*correlations)

    plt.figure(figsize=(12, 6))
    plt.bar(features, importance, color=colors[0])
    plt.xticks(rotation=45, ha="right")
    plt.title("Feature Importance (Based on Absolute Correlation with Target)")
    plt.tight_layout()
    save_figure(plt.gcf(), "feature_importance")
    plt.show()


def plot_missing_values(df):
    missing_pct = df.isna().mean().sort_values(ascending=False)
    ax = sns.barplot(
        x=missing_pct.values * 100, y=missing_pct.index, orient="h", color=colors[0]
    )
    ax.set(xlabel="Missing (%)", ylabel="Column", title="Missing Values by Feature")
    plt.tight_layout()
    save_figure(plt.gcf(), "missing_values")
    plt.show()


def plot_churn_by_region(df):
    tmp = df.copy()
    tmp["REGION"] = tmp["REGION"].fillna("Unknown")
    order = (
        tmp.groupby("REGION")["CHURN"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .index
    )
    ax = sns.barplot(
        data=tmp[tmp["REGION"].isin(order)],
        x="REGION",
        y="CHURN",
        order=order,
        color=colors[0],
    )
    ax.set(title="Churn Rate by REGION (Top 15)", xlabel="REGION", ylabel="Churn Rate")
    ax.tick_params(axis="x", rotation=60)
    add_bar_labels(ax, fmt="{:.1f}%")
    plt.tight_layout()
    save_figure(plt.gcf(), "churn_by_region")
    plt.show()


def plot_missingness_effect(df):
    cols_to_check = [
        "REGION",
        "MONTANT",
        "FREQUENCE_RECH",
        "REVENUE",
        "ARPU_SEGMENT",
        "FREQUENCE",
        "DATA_VOLUME",
        "ON_NET",
        "ORANGE",
        "TIGO",
        "ZONE1",
        "ZONE2",
        "TOP_PACK",
        "FREQ_TOP_PACK",
    ]
    tmp = df[cols_to_check + ["CHURN"]].copy()
    tmp["n_missing"] = tmp[cols_to_check].isna().sum(axis=1)

    # bin the missing counts
    tmp["missing_bin"] = pd.cut(
        tmp["n_missing"],
        bins=[-0.5, 0.5, 2.5, 5.5, 8.5, 14.5],
        labels=["0", "1-2", "3-5", "6-8", "9-14"],
    )
    order = ["0", "1-2", "3-5", "6-8", "9-14"]
    ax = sns.barplot(data=tmp, x="missing_bin", y="CHURN", order=order)
    ax.set(
        title="Churn Rate vs Number of Missing Fields",
        xlabel="# Missing Fields (binned)",
        ylabel="Churn Rate",
    )
    add_bar_labels(ax, fmt="{:.1f}%")
    plt.tight_layout()
    save_figure(plt.gcf(), "missingness_effect")
    plt.show()


def plot_histogram_of_numerical(df):
    """
    Plot histogram of a single numerical feature
    """
    # Histogram of Numerical Features
    fig, ax = plt.subplots(figsize=(14, 14))
    df.hist(bins=30, ax=ax, color=colors[0], histtype="bar")
    ax.legend(loc="upper right", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "histogram_of_numerical")
    plt.show()


def plot_churn_by_regularity(df):
    """
    Plot relationship between customer regularity and churn
    """
    plt.figure(figsize=(10, 6))
    sns.boxplot(
        data=df, x="CHURN", y="REGULARITY", palette=colors
    )
    plt.title("Customer Regularity vs Churn")
    save_figure(plt.gcf(), "churn_by_regularity")
    plt.tight_layout()
    plt.show()


def plot_stacked_churn_by_category(df, column, top_n=None):
    """
    Stacked bar: proportion of Non-Churn (0) vs Churn (1) within each category.
    Optionally limit to top_n categories by count.
    """
    tmp = df.copy()
    if top_n is not None:
        top_vals = tmp[column].value_counts().head(top_n).index
        tmp = tmp[tmp[column].isin(top_vals)]
    ct = (
        pd.crosstab(tmp[column], tmp["CHURN"], normalize="index")
        .reindex(columns=[0, 1])
        .fillna(0)
    )
    ax = ct.plot(
        kind="bar", stacked=True, figsize=(12, 6), color=[colors[0], colors[1]]
    )
    ax.set_xlabel(column)
    ax.set_ylabel("Proportion")
    ax.set_title(f"Churn Split within {column}")
    ax.legend(title="CHURN", loc="upper right", labels=["0 = No", "1 = Yes"])
    # annotate %
    for p in ax.patches:
        width, height = p.get_width(), p.get_height()
        if height > 0.02:
            x, y = p.get_xy()
            ax.text(
                x + width / 2,
                y + height / 2,
                f"{height * 100:.0f}%",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
            )
    plt.tight_layout()
    save_figure(plt.gcf(), f"stacked_churn_by_{column}")
    plt.show()


def plot_countplot_with_hue(df, column, top_n=None, order=None):
    """
    Countplot with CHURN hue to show absolute counts per category split by churn.
    """
    tmp = df.copy()
    if top_n is not None and order is None:
        order = tmp[column].value_counts().head(top_n).index
    plt.figure(figsize=(12, 6))
    sns.countplot(data=tmp, x=column, hue="CHURN", order=order, palette=colors)
    plt.title(f"Counts of {column} by CHURN")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="CHURN", labels=["0 = No", "1 = Yes"])
    plt.tight_layout()
    save_figure(plt.gcf(), f"countplot_{column}")
    plt.show()


def plot_scatter_by_churn(df, x, y, alpha=0.6):
    """
    Scatter of two numeric features colored by churn.
    """
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x=x, y=y, hue="CHURN", palette=colors, alpha=alpha)
    plt.title(f"{y} vs {x} by CHURN")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend(title="CHURN", labels=["0 = No", "1 = Yes"])
    plt.tight_layout()
    save_figure(plt.gcf(), f"scatter_{x}_vs_{y}")
    plt.show()
