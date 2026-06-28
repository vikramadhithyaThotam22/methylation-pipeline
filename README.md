# WGBS / RRBS Differential Methylation Pipeline

A Python pipeline for whole-genome bisulfite sequencing (WGBS) and reduced representation bisulfite sequencing (RRBS) analysis — from Bismark coverage files to publication-ready DMR results.

## What it does

| Step | Method | Output |
|---|---|---|
| Load & filter | Bismark 6-col coverage | Per-sample CpG DataFrames (min coverage filter) |
| QC | matplotlib / seaborn | Coverage distributions, global methylation, sample correlation |
| Shared CpG matrix | pandas intersection | CpGs covered in all samples |
| CpG-level testing | Welch t-test + BH FDR | `cpg_stats.csv` (all CpGs) |
| DMR calling | Sliding merge of sig CpGs | `dmrs.csv` (hyper/hypo DMRs) |
| Visualization | matplotlib / seaborn | PCA, volcano, Manhattan, DMR heatmap |

## Quickstart

```bash
# 1. Install
pip install -r requirements.txt

# 2. Generate demo data (synthetic Bismark cov files, 4 ctrl + 4 treat)
python data/generate_demo_data.py

# 3. Run
python pipeline.py \
  --samples   data/samples.csv \
  --metadata  data/metadata.csv \
  --condition condition \
  --group-a   control \
  --group-b   treatment \
  --outdir    results
```

## Real data (Bismark output)

This pipeline reads standard Bismark `bismark2bedGraph` / `coverage2cytosine` output directly:

```
chr1    10468    10469    100.0    5    0
chr1    10470    10471    66.67    4    2
```

Point `samples.csv` at your real `.bismark.cov` or `_CpG_report.txt` files.

## Input format

**samples.csv** (no header):
```
ctrl_1,/path/to/ctrl_1.bismark.cov
ctrl_2,/path/to/ctrl_2.bismark.cov
treat_1,/path/to/treat_1.bismark.cov
```

**metadata.csv**:
```
sample,condition,age
ctrl_1,control,45
treat_1,cancer,52
```

## Parameters

| Flag | Default | Description |
|---|---|---|
| `--min-coverage` | 5 | Min read depth to include a CpG |
| `--padj-thresh` | 0.05 | BH-adjusted FDR cutoff |
| `--diff-thresh` | 0.1 | Min \|Δmethylation\| (0–1 scale) |
| `--max-gap` | 300 | Max bp between CpGs to merge into a DMR |
| `--min-cpgs` | 3 | Min CpGs required per DMR |

## Output

```
results/
├── cpg_stats.csv              # CpG-level stats (all tested CpGs)
├── dmrs.csv                   # DMR table (chr, start, end, Δmeth, FDR)
├── pca_methylation.png
├── volcano_cpg.png
├── manhattan_cpg.png
├── heatmap_dmr_cpgs.png
└── qc/
    ├── qc_distributions.png
    ├── qc_global_methylation.png
    ├── qc_sample_correlation.png
    └── qc_summary.csv
```

## Tech stack

- pandas / numpy / scipy — data handling and Welch t-test
- statsmodels — Benjamini-Hochberg FDR correction
- scikit-learn — PCA
- matplotlib / seaborn — visualization

## Skills demonstrated

- Bismark output parsing and QC
- CpG-level statistical testing with multiple testing correction
- DMR identification by genomic proximity merging
- Manhattan plot, volcano plot, and methylation heatmap generation
- Clean modular Python for reproducible bioinformatics

---

*Available for WGBS, RRBS, DNA methylation array (850K/450K), RNA-seq, and variant calling projects.*  
*Contact: tvikramadhithya22@gmail.com*
