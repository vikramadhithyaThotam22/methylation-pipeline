"""
Differentially Methylated Region (DMR) calling.

Strategy:
  1. Test each CpG with a two-sided t-test (Welch's) between conditions.
  2. Apply Benjamini-Hochberg FDR correction.
  3. Merge adjacent significant CpGs within a window into DMRs.
  4. Filter DMRs by minimum CpG count and mean methylation difference.
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from pathlib import Path


def test_cpgs(meth_matrix: pd.DataFrame, metadata: pd.DataFrame,
              condition_col: str, group_a: str, group_b: str) -> pd.DataFrame:
    """Welch t-test per CpG between two conditions. Returns CpG-level stats."""
    samples_a = metadata[metadata[condition_col] == group_a].index.tolist()
    samples_b = metadata[metadata[condition_col] == group_b].index.tolist()

    samples_a = [s for s in samples_a if s in meth_matrix.columns]
    samples_b = [s for s in samples_b if s in meth_matrix.columns]

    if not samples_a or not samples_b:
        raise ValueError(f"No samples found for groups '{group_a}' or '{group_b}'")

    vals_a = meth_matrix[samples_a]
    vals_b = meth_matrix[samples_b]

    t_stats, p_vals = stats.ttest_ind(
        vals_a.values.T, vals_b.values.T,
        equal_var=False, nan_policy="omit"
    )

    mean_diff = vals_b.mean(axis=1).values - vals_a.mean(axis=1).values
    mean_a    = vals_a.mean(axis=1).values
    mean_b    = vals_b.mean(axis=1).values

    _, padj, _, _ = multipletests(np.nan_to_num(p_vals, nan=1.0), method="fdr_bh")

    results = meth_matrix.index.to_frame(index=False)
    results["mean_meth_a"]  = mean_a
    results["mean_meth_b"]  = mean_b
    results["mean_diff"]    = mean_diff
    results["t_stat"]       = t_stats
    results["pvalue"]       = p_vals
    results["padj"]         = padj
    return results.set_index(["chr", "pos"])


def call_dmrs(cpg_stats: pd.DataFrame, padj_thresh: float = 0.05,
              diff_thresh: float = 0.1, max_gap: int = 300,
              min_cpgs: int = 3) -> pd.DataFrame:
    """
    Merge significant CpGs into DMRs.
    max_gap  : max distance (bp) between consecutive CpGs to be merged
    min_cpgs : minimum CpGs per DMR
    diff_thresh : minimum |mean methylation difference| to keep a DMR
    """
    sig = cpg_stats[
        (cpg_stats["padj"] < padj_thresh) &
        (cpg_stats["mean_diff"].abs() >= diff_thresh)
    ].copy().reset_index()

    if sig.empty:
        print("No significant CpGs found for DMR calling.")
        return pd.DataFrame()

    sig = sig.sort_values(["chr", "pos"])
    dmrs = []
    current = None

    for _, row in sig.iterrows():
        if current is None:
            current = {"chr": row["chr"], "start": row["pos"], "end": row["pos"],
                       "cpgs": [row]}
        elif row["chr"] == current["chr"] and (row["pos"] - current["end"]) <= max_gap:
            current["end"] = row["pos"]
            current["cpgs"].append(row)
        else:
            dmrs.append(current)
            current = {"chr": row["chr"], "start": row["pos"], "end": row["pos"],
                       "cpgs": [row]}
    if current:
        dmrs.append(current)

    records = []
    for d in dmrs:
        if len(d["cpgs"]) < min_cpgs:
            continue
        cpg_df = pd.DataFrame(d["cpgs"])
        records.append({
            "chr":         d["chr"],
            "start":       d["start"],
            "end":         d["end"],
            "length_bp":   d["end"] - d["start"],
            "n_cpgs":      len(d["cpgs"]),
            "mean_diff":   cpg_df["mean_diff"].mean(),
            "mean_padj":   cpg_df["padj"].mean(),
            "min_padj":    cpg_df["padj"].min(),
            "direction":   "hyper" if cpg_df["mean_diff"].mean() > 0 else "hypo",
        })

    if not records:
        print("No DMRs passed min_cpgs filter. Try --max-gap or --min-cpgs.")
        return pd.DataFrame()

    dmr_df = pd.DataFrame(records).sort_values("min_padj").reset_index(drop=True)
    n_hyper = (dmr_df["direction"] == "hyper").sum()
    n_hypo  = (dmr_df["direction"] == "hypo").sum()
    print(f"DMRs called: {len(dmr_df)}  (hyper: {n_hyper}, hypo: {n_hypo})")
    return dmr_df


def save_results(cpg_stats: pd.DataFrame, dmrs: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cpg_stats.to_csv(out_dir / "cpg_stats.csv")
    if not dmrs.empty:
        dmrs.to_csv(out_dir / "dmrs.csv", index=False)
    print(f"Saved: {out_dir / 'cpg_stats.csv'}  ({len(cpg_stats):,} CpGs)")
    if not dmrs.empty:
        print(f"Saved: {out_dir / 'dmrs.csv'}  ({len(dmrs)} DMRs)")
