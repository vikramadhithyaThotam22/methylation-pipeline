import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def plot_coverage_distribution(samples: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    coverages = {name: df["coverage"].clip(upper=100) for name, df in samples.items()}
    methylations = {name: df["methylation"] for name, df in samples.items()}

    # Coverage histogram
    for name, cov in coverages.items():
        axes[0].hist(cov, bins=50, alpha=0.5, density=True, label=name)
    axes[0].set_xlabel("Read depth per CpG")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Coverage distribution (clipped at 100x)")
    axes[0].legend(fontsize=7)

    # Methylation distribution
    for name, meth in methylations.items():
        axes[1].hist(meth, bins=50, alpha=0.5, density=True, label=name)
    axes[1].set_xlabel("Methylation fraction")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Methylation distribution per sample")
    axes[1].legend(fontsize=7)

    plt.tight_layout()
    path = out_dir / "qc_distributions.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_global_methylation(samples: dict, metadata: pd.DataFrame,
                            condition_col: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame({
        "sample":      list(samples.keys()),
        "mean_meth":   [df["methylation"].mean() for df in samples.values()],
        "median_meth": [df["methylation"].median() for df in samples.values()],
        "n_cpgs":      [len(df) for df in samples.values()],
    }).set_index("sample")

    summary[condition_col] = metadata.loc[summary.index, condition_col]

    conditions = summary[condition_col].unique()
    palette = dict(zip(conditions, sns.color_palette("Set2", len(conditions))))

    fig, ax = plt.subplots(figsize=(max(6, len(samples) * 0.7), 5))
    colors = summary[condition_col].map(palette)
    bars = ax.bar(range(len(summary)), summary["mean_meth"] * 100,
                  color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)

    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels(summary.index, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Mean CpG methylation (%)")
    ax.set_title("Global CpG methylation per sample")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in palette.items()]
    ax.legend(handles=handles, title=condition_col)
    plt.tight_layout()

    path = out_dir / "qc_global_methylation.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

    summary.to_csv(out_dir / "qc_summary.csv")
    print(f"Saved: {out_dir / 'qc_summary.csv'}")
    return summary


def plot_sample_correlation(meth_matrix: pd.DataFrame, metadata: pd.DataFrame,
                            condition_col: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    corr = meth_matrix.corr()

    conditions = metadata[condition_col].unique()
    palette = dict(zip(conditions, sns.color_palette("Set2", len(conditions))))
    col_colors = metadata.loc[corr.index, condition_col].map(palette)

    g = sns.clustermap(corr, row_colors=col_colors, col_colors=col_colors,
                       cmap="RdYlBu_r", vmin=0.8, vmax=1.0, figsize=(8, 8))
    g.fig.suptitle("Sample-to-sample methylation correlation", y=1.02)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in palette.items()]
    g.ax_heatmap.legend(handles=handles, loc="upper left",
                        bbox_to_anchor=(1.3, 1.1), title=condition_col)

    path = out_dir / "qc_sample_correlation.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
