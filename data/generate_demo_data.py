"""
Generate synthetic Bismark coverage files for pipeline demo.
Simulates WGBS data: 4 control + 4 treatment samples across chr1-chr3.

Run: python data/generate_demo_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(99)

N_CPGS_PER_CHR = 5000
CHROMS = ["chr1", "chr2", "chr3"]
N_CTRL = 4
N_TREAT = 4
N_DMR_REGIONS = 60   # inject true DMRs
N_CPGS_PER_DMR = 10  # CpGs per DMR cluster

OUT = Path(__file__).parent


def generate_positions(chrom, n, start=10_000, max_pos=248_000_000):
    # CpG spacing: 50-150bp (realistic CpG density, keeps DMR clusters tight)
    gaps = rng.integers(50, 150, size=n)
    pos = start + np.cumsum(gaps)
    pos = pos[pos < max_pos]
    return [(chrom, int(p)) for p in pos]


def make_sample(positions, true_meth, noise_sd=0.03, mean_cov=30):
    rows = []
    for (chrom, pos), m in zip(positions, true_meth):
        cov = int(rng.negative_binomial(mean_cov, 0.6))
        cov = max(1, cov)
        m_noisy = np.clip(m + rng.normal(0, noise_sd), 0.01, 0.99)
        count_m = rng.binomial(cov, m_noisy)
        count_u = cov - count_m
        meth_pct = round(count_m / cov * 100, 2)
        rows.append([chrom, pos, pos + 1, meth_pct, count_m, count_u])
    return pd.DataFrame(rows, columns=["chr", "start", "end", "meth_pct", "count_M", "count_U"])


# ── Build positions and baseline methylation ──────────────────────────────────
all_positions = []
for chrom in CHROMS:
    all_positions.extend(generate_positions(chrom, N_CPGS_PER_CHR))

total = len(all_positions)
base_meth = rng.beta(2, 2, size=total)  # bimodal-ish background

# Inject DMRs — each cluster of N_CPGS_PER_DMR consecutive CpGs gets a shared effect
dmr_anchor_idx = rng.choice(total - N_CPGS_PER_DMR, N_DMR_REGIONS, replace=False)
dmr_effects = np.zeros(total)
for anchor in dmr_anchor_idx:
    cluster = np.arange(anchor, anchor + N_CPGS_PER_DMR)
    effect = rng.choice([-1, 1]) * rng.uniform(0.35, 0.55)
    dmr_effects[cluster] = effect

treat_meth = np.clip(base_meth + dmr_effects, 0.02, 0.98)

# ── Write sample files ────────────────────────────────────────────────────────
OUT.mkdir(exist_ok=True)
sample_rows = []

for i in range(N_CTRL):
    name = f"ctrl_{i+1}"
    df = make_sample(all_positions, base_meth)
    path = OUT / f"{name}.bismark.cov"
    df.to_csv(path, sep="\t", header=False, index=False)
    sample_rows.append([name, str(path)])

for i in range(N_TREAT):
    name = f"treat_{i+1}"
    df = make_sample(all_positions, treat_meth)
    path = OUT / f"{name}.bismark.cov"
    df.to_csv(path, sep="\t", header=False, index=False)
    sample_rows.append([name, str(path)])

# samples.csv
samples_df = pd.DataFrame(sample_rows, columns=["sample", "path"])
samples_df.to_csv(OUT / "samples.csv", header=False, index=False)

# metadata.csv
meta = pd.DataFrame({
    "sample":    [r[0] for r in sample_rows],
    "condition": ["control"] * N_CTRL + ["treatment"] * N_TREAT,
}).set_index("sample")
meta.to_csv(OUT / "metadata.csv")

print(f"Generated {N_CTRL + N_TREAT} Bismark coverage files  ({total:,} CpGs each)")
print(f"True DMR clusters injected: {N_DMR_REGIONS}")
print(f"\nRun pipeline with:")
print(f"  python pipeline.py \\")
print(f"    --samples data/samples.csv \\")
print(f"    --metadata data/metadata.csv \\")
print(f"    --condition condition \\")
print(f"    --group-a control \\")
print(f"    --group-b treatment \\")
print(f"    --outdir results")
