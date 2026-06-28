"""
Load and validate Bismark coverage files.

Bismark bismark2bedGraph output format (6-column):
    chr  start  end  methylation%  count_methylated  count_unmethylated

Also accepts Bismark CX_report / coverage2cytosine format (7-column):
    chr  pos  strand  count_M  count_U  context  trinucleotide
"""

import pandas as pd
import numpy as np
from pathlib import Path


BISMARK_COV_COLS  = ["chr", "start", "end", "methylation_pct", "count_M", "count_U"]
BISMARK_CX_COLS   = ["chr", "pos", "strand", "count_M", "count_U", "context", "trinuc"]


def load_bismark_coverage(path: str | Path, min_coverage: int = 5,
                          context: str = "CpG") -> pd.DataFrame:
    """
    Load a single Bismark coverage or CX_report file.
    Returns a DataFrame with columns: chr, pos, count_M, count_U, coverage, methylation.
    Filters to CpG context and minimum coverage.
    """
    path = Path(path)
    raw = pd.read_csv(path, sep="\t", header=None, low_memory=False)

    if raw.shape[1] == 6:
        raw.columns = BISMARK_COV_COLS
        raw["pos"] = raw["start"]
        df = raw[["chr", "pos", "count_M", "count_U"]].copy()
    elif raw.shape[1] >= 7:
        raw.columns = BISMARK_CX_COLS[:raw.shape[1]]
        if context != "all":
            raw = raw[raw["context"] == context]
        df = raw[["chr", "pos", "count_M", "count_U"]].copy()
    else:
        raise ValueError(f"Unrecognized Bismark format: {raw.shape[1]} columns in {path.name}")

    df = df.copy()
    df["coverage"]    = df["count_M"] + df["count_U"]
    df["methylation"] = df["count_M"] / df["coverage"].replace(0, np.nan)
    df = df[df["coverage"] >= min_coverage].dropna(subset=["methylation"])
    df["chr"] = df["chr"].astype(str)
    df["pos"] = df["pos"].astype(int)
    return df.reset_index(drop=True)


def load_all_samples(sample_paths: dict[str, str | Path],
                     min_coverage: int = 5,
                     context: str = "CpG") -> dict[str, pd.DataFrame]:
    """
    Load multiple Bismark files. Returns {sample_name: DataFrame}.
    sample_paths: {"ctrl_1": "path/to/ctrl_1.cov", ...}
    """
    samples = {}
    for name, path in sample_paths.items():
        print(f"  Loading {name}...")
        samples[name] = load_bismark_coverage(path, min_coverage=min_coverage, context=context)
        print(f"    {len(samples[name]):,} CpGs retained (min_coverage={min_coverage})")
    return samples


def build_cpg_matrix(samples: dict[str, pd.DataFrame],
                     min_samples: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Merge all samples into a shared CpG matrix.
    Returns:
        methylation_matrix : CpGs x samples (methylation fraction 0-1)
        coverage_matrix    : CpGs x samples (read depth)
    """
    if min_samples is None:
        min_samples = len(samples)

    dfs = []
    for name, df in samples.items():
        df = df.set_index(["chr", "pos"])[["methylation", "coverage"]].copy()
        df.columns = pd.MultiIndex.from_tuples([(name, "meth"), (name, "cov")])
        dfs.append(df)

    merged = pd.concat(dfs, axis=1)
    meth_cols = [c for c in merged.columns if c[1] == "meth"]
    cov_cols  = [c for c in merged.columns if c[1] == "cov"]

    meth = merged[meth_cols].droplevel(1, axis=1)
    cov  = merged[cov_cols].droplevel(1, axis=1)

    # Keep CpGs covered in at least min_samples samples
    mask = meth.notna().sum(axis=1) >= min_samples
    meth = meth[mask].fillna(meth[mask].median())
    cov  = cov[mask].fillna(0)

    print(f"Shared CpG matrix: {meth.shape[0]:,} sites × {meth.shape[1]} samples")
    return meth, cov
