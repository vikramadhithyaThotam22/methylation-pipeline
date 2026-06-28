import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.decomposition import PCA
from pathlib import Path


def plot_pca(meth_matrix: pd.DataFrame, metadata: pd.DataFrame,
             condition_col: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = meth_matrix.T.dropna(axis=1)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(mat.values)
    var = pca.explained_variance_ratio_ * 100

    df = pd.DataFrame(coords, index=mat.index, columns=["PC1", "PC2"])
    df[condition_col] = metadata.loc[df.index, condition_col].values

    conditions = df[condition_col].unique()
    palette = dict(zip(conditions, sns.color_palette("Set2", len(conditions))))

    fig, ax = plt.subplots(figsize=(7, 6))
    for cond, grp in df.groupby(condition_col):
        ax.scatter(grp["PC1"], grp["PC2"], label=cond, color=palette[cond],
                   s=90, edgecolors="black", linewidths=0.5, alpha=0.9)
        for _, row in grp.iterrows():
            ax.annotate(row.name, (row["PC1"], row["PC2"]),
                        textcoords="offset points", xytext=(6, 3), fontsize=7)

    ax.set_xlabel(f"PC1 ({var[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% variance)")
    ax.set_title("PCA of CpG methylation")
    ax.legend(title=condition_col)
    plt.tight_layout()

    path = out_dir / "pca_methylation.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_volcano(cpg_stats: pd.DataFrame, out_dir: Path,
                 diff_thresh: float = 0.1, padj_thresh: float = 0.05,
                 group_a: str = "group_a", group_b: str = "group_b"):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = cpg_stats.dropna(subset=["mean_diff", "padj"]).copy()
    df["-log10(padj)"] = -np.log10(df["padj"].clip(lower=1e-300))

    def _cat(row):
        if row["padj"] < padj_thresh and row["mean_diff"] > diff_thresh:
            return "Hyper"
        if row["padj"] < padj_thresh and row["mean_diff"] < -diff_thresh:
            return "Hypo"
        return "NS"

    df["category"] = df.apply(_cat, axis=1)
    counts = df["category"].value_counts()

    colors = {"Hyper": "#E64B35", "Hypo": "#4DBBD5", "NS": "#B0B0B0"}
    sizes  = {"Hyper": 12, "Hypo": 12, "NS": 4}

    fig, ax = plt.subplots(figsize=(8, 7))
    for cat, grp in df.groupby("category"):
        ax.scatter(grp["mean_diff"], grp["-log10(padj)"],
                   c=colors[cat], s=sizes[cat], alpha=0.5, label=cat, linewidths=0)

    ax.axhline(-np.log10(padj_thresh), color="gray", linestyle="--", linewidth=0.8)
    ax.axvline( diff_thresh,  color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(-diff_thresh,  color="gray", linestyle="--", linewidth=0.8)

    ax.set_xlabel(f"Mean Δ methylation  ({group_b} − {group_a})", fontsize=12)
    ax.set_ylabel("-log10(adjusted p-value)", fontsize=12)
    ax.set_title(
        f"CpG methylation  |  Hyper: {counts.get('Hyper', 0)}  "
        f"Hypo: {counts.get('Hypo', 0)}  NS: {counts.get('NS', 0)}",
        fontsize=11
    )
    ax.legend(title="Methylation change")
    plt.tight_layout()

    path = out_dir / "volcano_cpg.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_dmr_heatmap(meth_matrix: pd.DataFrame, dmrs: pd.DataFrame,
                     metadata: pd.DataFrame, condition_col: str,
                     out_dir: Path, top_n: int = 30):
    out_dir.mkdir(parents=True, exist_ok=True)
    if dmrs.empty:
        print("No DMRs to plot.")
        return

    top_dmrs = dmrs.nsmallest(top_n, "min_padj")
    cpg_rows = []
    for _, dmr in top_dmrs.iterrows():
        mask = (
            (meth_matrix.index.get_level_values("chr") == dmr["chr"]) &
            (meth_matrix.index.get_level_values("pos") >= dmr["start"]) &
            (meth_matrix.index.get_level_values("pos") <= dmr["end"])
        )
        cpg_rows.append(meth_matrix[mask])

    if not cpg_rows:
        print("Could not extract CpGs for DMR heatmap.")
        return

    mat = pd.concat(cpg_rows)
    mat.index = [f"{c}:{p}" for c, p in mat.index]
    mat = mat.dropna()

    conditions = metadata[condition_col].unique()
    col_colors_palette = dict(zip(conditions, sns.color_palette("Set2", len(conditions))))
    col_colors = metadata.loc[mat.columns, condition_col].map(col_colors_palette)

    height = min(2 + len(mat) * 0.18, 22)
    g = sns.clustermap(mat, col_colors=col_colors, cmap="RdBu_r",
                       vmin=0, vmax=1, yticklabels=True, xticklabels=True,
                       figsize=(10, height),
                       dendrogram_ratio=(0.1, 0.05),
                       cbar_pos=(0.02, 0.8, 0.03, 0.15))
    g.ax_heatmap.set_xlabel("Sample")
    g.ax_heatmap.set_ylabel("CpG (chr:pos)")
    g.fig.suptitle(f"CpGs within top {len(top_dmrs)} DMRs", y=1.01)

    handles = [mpatches.Patch(color=c, label=l) for l, c in col_colors_palette.items()]
    g.ax_heatmap.legend(handles=handles, loc="upper left",
                        bbox_to_anchor=(1.15, 1.05), title=condition_col)

    path = out_dir / "heatmap_dmr_cpgs.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_dmr_manhattan(cpg_stats: pd.DataFrame, dmrs: pd.DataFrame,
                       out_dir: Path, padj_thresh: float = 0.05):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = cpg_stats.dropna(subset=["padj"]).reset_index().copy()
    df["-log10(padj)"] = -np.log10(df["padj"].clip(lower=1e-300))

    # Assign cumulative genomic position
    chrom_order = sorted(df["chr"].unique(),
                         key=lambda c: int(c.replace("chr", "")) if c.replace("chr", "").isdigit() else 99)
    offsets, tick_pos, tick_labels = {}, [], []
    cumulative = 0
    for chrom in chrom_order:
        sub = df[df["chr"] == chrom]
        offsets[chrom] = cumulative
        tick_pos.append(cumulative + (sub["pos"].max() - sub["pos"].min()) / 2)
        tick_labels.append(chrom.replace("chr", ""))
        cumulative += sub["pos"].max() - sub["pos"].min() + 1_000_000

    df["x"] = df.apply(lambda r: r["pos"] + offsets.get(r["chr"], 0), axis=1)
    colors = [("#4DBBD5" if i % 2 == 0 else "#3A86A6") for i, c in enumerate(chrom_order)]
    chrom_colors = dict(zip(chrom_order, colors))
    df["color"] = df["chr"].map(chrom_colors)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(df["x"], df["-log10(padj)"], c=df["color"], s=3, alpha=0.5, linewidths=0)

    # Highlight DMR regions
    if not dmrs.empty:
        for _, dmr in dmrs.iterrows():
            if dmr["chr"] in offsets:
                x0 = dmr["start"] + offsets[dmr["chr"]]
                x1 = dmr["end"]   + offsets[dmr["chr"]]
                ax.axvspan(x0, x1, alpha=0.15,
                           color="#E64B35" if dmr["direction"] == "hyper" else "#2196F3")

    ax.axhline(-np.log10(padj_thresh), color="red", linestyle="--", linewidth=0.8)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, fontsize=7)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("-log10(adjusted p-value)")
    ax.set_title("Manhattan plot — differential CpG methylation")
    plt.tight_layout()

    path = out_dir / "manhattan_cpg.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")
