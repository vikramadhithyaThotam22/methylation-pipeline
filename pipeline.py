"""
WGBS/RRBS Differential Methylation Pipeline
=============================================
Loads Bismark coverage files → QC → shared CpG matrix → DMR calling → figures.

Usage:
    python pipeline.py --samples samples.csv \
                       --metadata metadata.csv \
                       --condition condition \
                       --group-a control \
                       --group-b treatment \
                       --outdir results

samples.csv format (no header, two columns: sample_name, file_path):
    ctrl_1,data/ctrl_1.bismark.cov
    ctrl_2,data/ctrl_2.bismark.cov
    treat_1,data/treat_1.bismark.cov

metadata.csv format (index = sample name):
    sample,condition
    ctrl_1,control
    ctrl_2,control
    treat_1,treatment
"""

import argparse
import pandas as pd
from pathlib import Path

from utils.load   import load_all_samples, build_cpg_matrix
from utils.qc     import plot_coverage_distribution, plot_global_methylation, plot_sample_correlation
from utils.dmr    import test_cpgs, call_dmrs, save_results
from utils.plots  import plot_pca, plot_volcano, plot_dmr_heatmap, plot_dmr_manhattan


def parse_args():
    p = argparse.ArgumentParser(description="WGBS/RRBS differential methylation pipeline")
    p.add_argument("--samples",      required=True, help="CSV: sample_name,bismark_cov_path (no header)")
    p.add_argument("--metadata",     required=True, help="CSV with sample info (index = sample name)")
    p.add_argument("--condition",    required=True, help="Metadata column to test (e.g. 'condition')")
    p.add_argument("--group-a",      required=True, help="Reference/baseline group")
    p.add_argument("--group-b",      required=True, help="Comparison group")
    p.add_argument("--outdir",       default="results",  help="Output directory")
    p.add_argument("--min-coverage", type=int,   default=5,    help="Min read depth per CpG (default: 5)")
    p.add_argument("--padj-thresh",  type=float, default=0.05, help="FDR threshold (default: 0.05)")
    p.add_argument("--diff-thresh",  type=float, default=0.1,  help="Min |Δmethylation| (default: 0.1)")
    p.add_argument("--max-gap",      type=int,   default=300,  help="Max bp gap within DMR (default: 300)")
    p.add_argument("--min-cpgs",     type=int,   default=3,    help="Min CpGs per DMR (default: 3)")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 58)
    print("  WGBS/RRBS Differential Methylation Pipeline")
    print("=" * 58)

    # ── 1. Load inputs ────────────────────────────────────────
    print("\n[1/6] Loading inputs...")
    sample_map = pd.read_csv(args.samples, header=None, index_col=0).squeeze().to_dict()
    metadata   = pd.read_csv(args.metadata, index_col=0)

    shared = [s for s in sample_map if s in metadata.index]
    sample_map = {s: sample_map[s] for s in shared}
    metadata   = metadata.loc[shared]
    print(f"      {len(sample_map)} samples loaded")

    # ── 2. Load Bismark coverage files ────────────────────────
    print("\n[2/6] Loading Bismark coverage files...")
    samples = load_all_samples(sample_map, min_coverage=args.min_coverage)

    # ── 3. QC ─────────────────────────────────────────────────
    print("\n[3/6] QC...")
    qc_dir = out_dir / "qc"
    plot_coverage_distribution(samples, qc_dir)
    plot_global_methylation(samples, metadata, args.condition, qc_dir)

    # ── 4. Build shared CpG matrix ────────────────────────────
    print("\n[4/6] Building shared CpG matrix...")
    meth_matrix, _ = build_cpg_matrix(samples)
    plot_sample_correlation(meth_matrix, metadata, args.condition, qc_dir)
    plot_pca(meth_matrix, metadata, args.condition, out_dir)

    # ── 5. DMR calling ────────────────────────────────────────
    print("\n[5/6] Testing differential methylation...")
    cpg_stats = test_cpgs(meth_matrix, metadata, args.condition,
                          args.group_a, args.group_b)
    dmrs = call_dmrs(cpg_stats, padj_thresh=args.padj_thresh,
                     diff_thresh=args.diff_thresh,
                     max_gap=args.max_gap, min_cpgs=args.min_cpgs)
    save_results(cpg_stats, dmrs, out_dir)

    # ── 6. Visualizations ─────────────────────────────────────
    print("\n[6/6] Generating figures...")
    plot_volcano(cpg_stats, out_dir, args.diff_thresh, args.padj_thresh,
                 group_a=args.group_a, group_b=args.group_b)
    if not dmrs.empty:
        plot_dmr_heatmap(meth_matrix, dmrs, metadata, args.condition, out_dir)
        plot_dmr_manhattan(cpg_stats, dmrs, out_dir, args.padj_thresh)

    print("\n" + "=" * 58)
    print(f"  Done. Outputs saved to: {out_dir.resolve()}")
    print("=" * 58)


if __name__ == "__main__":
    main()
