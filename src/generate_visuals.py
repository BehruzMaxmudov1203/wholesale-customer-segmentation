"""Generate the README figures from the segmentation pipeline.

All numbers, cluster labels and the selected k come from
``src.segmentation.run``; nothing is hard-coded here.

Usage: ``python -m src.generate_visuals [--figures-dir figures] [--clusters K]``
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

try:
    from src import segmentation as seg
except ModuleNotFoundError:  # executed as `python src/generate_visuals.py`
    import segmentation as seg  # type: ignore[no-redef]

DEFAULT_FIGURES_DIR = seg.ROOT / "figures"
PALETTE = ["#2b5c8f", "#e6550d", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_spending_distributions(df, feature_cols, path: Path) -> Path:
    # Box statistics are computed on log10 values, so the whiskers (1.5 x IQR)
    # match the log axis; tick labels show the original monetary units.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    colors = sns.color_palette("mako", len(feature_cols))
    for color, col, ax in zip(colors, feature_cols, axes.flatten(), strict=True):
        sns.boxplot(y=np.log10(df[col]), ax=ax, color=color, width=0.4, fliersize=3)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{v:.0f}}}$"))
        ax.set_title(f"{col} (skewness {df[col].skew():.1f})", fontweight="bold")
        ax.set_ylabel("Annual spending (m.u., log scale)")
    fig.suptitle("Annual spending by category", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_correlations(df, feature_cols, path: Path) -> Path:
    corr = np.log1p(df[feature_cols]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=1,
        ax=ax,
    )
    ax.set_title("Pearson correlation of log1p(spending)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_k_selection(evaluation, selected_k: int, path: Path) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.8))
    ks = evaluation["k"]
    ax1.plot(ks, evaluation["inertia"], marker="o")
    ax1.set_title("Inertia (within-cluster sum of squares)", fontweight="bold")
    ax2.plot(ks, evaluation["silhouette"], marker="s", color="#2ca02c")
    ax2.set_title("Silhouette score", fontweight="bold")
    ax3.errorbar(
        ks,
        evaluation["bootstrap_ari_mean"],
        yerr=evaluation["bootstrap_ari_std"],
        marker="D",
        color="#9467bd",
        capsize=4,
    )
    ax3.axhline(
        seg.MIN_BOOTSTRAP_ARI,
        color="grey",
        linestyle=":",
        label=f"stability threshold ({seg.MIN_BOOTSTRAP_ARI})",
    )
    ax3.set_title("Bootstrap stability (ARI, mean ± std)", fontweight="bold")
    ax3.legend(loc="lower left")
    for ax in (ax1, ax2, ax3):
        ax.axvline(selected_k, color="#d62728", linestyle="--", label=f"selected k={selected_k}")
        ax.set_xlabel("Number of clusters k")
        ax.set_xticks(ks)
        ax.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()
    fig.suptitle("Choosing k on log1p-transformed, standardised spending", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_pca(segmented, pca, labels: dict[int, str], path: Path) -> Path:
    ratio = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(11, 7))
    for cluster in sorted(segmented["Cluster"].unique()):
        sub = segmented[segmented["Cluster"] == cluster]
        ax.scatter(
            sub["PCA1"],
            sub["PCA2"],
            s=40,
            alpha=0.75,
            edgecolors="w",
            linewidths=0.5,
            color=PALETTE[cluster % len(PALETTE)],
            label=f"{labels[cluster]} (n={len(sub)})",
        )
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%} of variance)")
    ax.set_title("Segments in the first two principal components", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    return _save(fig, path)


def plot_segment_spending(segmented, feature_cols, path: Path) -> Path:
    medians = segmented.groupby("Cluster")[list(feature_cols)].median()
    overall = segmented[list(feature_cols)].median()
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(feature_cols))
    width = 0.8 / (len(medians) + 1)
    ax.bar(
        x - 0.4 + width / 2,
        overall,
        width,
        label="All customers",
        color="#bbbbbb",
        edgecolor="black",
    )
    for i, (cluster, row) in enumerate(medians.iterrows(), start=1):
        ax.bar(
            x - 0.4 + width * (i + 0.5),
            row,
            width,
            label=f"Segment {cluster}",
            color=PALETTE[cluster % len(PALETTE)],
            edgecolor="black",
        )
    ax.set_xticks(x, feature_cols)
    ax.set_ylabel("Median annual spending (m.u.)")
    ax.set_title("Median spending per category and segment", fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    fig.tight_layout()
    return _save(fig, path)


def plot_channel_region(segmented, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, column, names in (
        (axes[0], "Channel", seg.CHANNELS),
        (axes[1], "Region", seg.REGIONS),
    ):
        named = segmented[column].map(names)
        table = (
            named.groupby(segmented["Cluster"]).value_counts(normalize=True).unstack(fill_value=0)
            * 100
        )
        table.plot(kind="bar", stacked=True, ax=ax, edgecolor="black", alpha=0.85, rot=0)
        ax.set_xticks(range(len(table)), [f"Segment {c}" for c in table.index], rotation=0)
        ax.set_xlabel("")
        ax.set_ylabel("Share of segment (%)")
        ax.set_title(f"{column} composition by segment", fontweight="bold")
        ax.legend(title=column)
    fig.tight_layout()
    return _save(fig, path)


def generate_figures(result: dict, figures_dir: Path) -> list[Path]:
    """Write the six README figures and return their paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    segmented = result["segmented"]
    metrics = result["metrics"]
    feature_cols = metrics["data"]["spending_columns"]
    labels = {int(c): s["label"] for c, s in metrics["segments"].items()}
    sns.set_theme(style="whitegrid")
    return [
        plot_spending_distributions(
            segmented, feature_cols, figures_dir / "01_spending_distributions.png"
        ),
        plot_correlations(segmented, feature_cols, figures_dir / "02_correlation_heatmap.png"),
        plot_k_selection(
            result["evaluation"],
            metrics["selected"]["k"],
            figures_dir / "03_elbow_silhouette_analysis.png",
        ),
        plot_pca(segmented, result["pca"], labels, figures_dir / "04_pca_clusters_2d.png"),
        plot_segment_spending(
            segmented, feature_cols, figures_dir / "05_cluster_spending_comparison.png"
        ),
        plot_channel_region(segmented, figures_dir / "06_channel_region_breakdown.png"),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the README figures")
    parser.add_argument("--data", default=seg.DEFAULT_DATA_PATH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--clusters", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=seg.N_BOOTSTRAP)
    args = parser.parse_args(argv)
    result = seg.run(args.data, args.clusters, n_bootstrap=args.bootstrap)
    for path in generate_figures(result, args.figures_dir):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
