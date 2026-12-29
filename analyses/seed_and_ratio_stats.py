"""Confidence intervals of the recovery ratio and tests for each training seed, from the per-subject result files.

1. Recovery ratio on P3 = median over subjects of the paired RSI gain of FODRefine-path over CSD (networks averaged
   over their three seeds within subject) / median over subjects of the own-subject loss (reference RSI - CSD RSI).
   This is the ratio reported in the paper (0.23, 0.36 and 0.42 with 12, 35 and 100 training subjects). 95% CI:
   percentile bootstrap over subjects (numerator and denominator resampled jointly), B = 10,000, seed 2026.
2. Per-seed paired comparisons on P1-P3 (descriptive, two-sided Wilcoxon signed-rank, no multiplicity correction):
   FODRefine-path seed s - CSD, FODRefine-voxel seed s - CSD and FODRefine-path seed s - FODRefine-voxel seed s
   (RSI), for s = 0, 1, 2, with 12, 35 and 100 training subjects. 95% CI of the median: percentile bootstrap, B = 10,000.
Inputs: run/results (12 subjects), outputs_train35/results and outputs_train100/results: learned.csv, protocols.csv, h1_reference.csv.
Outputs: analyses/ratio_ci.csv, analyses/seed_tests.csv (one row per test). Run: python seed_and_ratio_stats.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RESULTS_ROOT", os.path.dirname(HERE))  # folder with run/, outputs_train35/, outputs_train100/, fodnet_train100/ (see analyses/README.md)
RUNS = {12: os.path.join(ROOT, "run", "results"), 35: os.path.join(ROOT, "outputs_train35", "results"),
        100: os.path.join(ROOT, "outputs_train100", "results")}
B, SEED = 10_000, 2026
COLS = ["sid", "protocol", "method", "rsi_ree_all"]


def load(run_dir):
    learned = pd.read_csv(os.path.join(run_dir, "learned.csv"), usecols=COLS)
    classical = pd.read_csv(os.path.join(run_dir, "protocols.csv"), usecols=COLS)
    ref = pd.read_csv(os.path.join(run_dir, "h1_reference.csv"), usecols=COLS)
    ref = ref[ref.method == "msmt_csd"].set_index("sid").rsi_ree_all.rename("ref")
    return learned, classical, ref


def per_subject(learned, classical, protocol):
    csd = classical[(classical.protocol == protocol) & (classical.method == "csd")].set_index("sid").rsi_ree_all
    out = {"csd": csd}
    for variant in ("path", "voxel"):
        for s in (0, 1, 2):
            m = f"net_{variant}_s{s}"
            out[m] = learned[(learned.protocol == protocol) & (learned.method == m)].set_index("sid").rsi_ree_all
    return pd.DataFrame(out)


def boot_median_ci(x, rng):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), (B, len(x)))
    meds = np.median(x[idx], axis=1)
    return np.percentile(meds, [2.5, 97.5])


ratio_rows, test_rows = [], []
for n_train, run_dir in RUNS.items():
    learned, classical, ref = load(run_dir)
    # 1. recovery ratio on P3
    d = per_subject(learned, classical, "P3").join(ref, how="inner")
    d["path"] = d[[f"net_path_s{s}" for s in (0, 1, 2)]].mean(axis=1)
    d = d[["ref", "csd", "path"]].dropna()
    gain, loss = (d.path - d.csd).to_numpy(), (d.ref - d.csd).to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), (B, len(d)))
    ratios = np.median(gain[idx], axis=1) / np.median(loss[idx], axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    ratio_rows.append(dict(n_train=n_train, protocol="P3", n=len(d), median_gain=np.median(gain), median_loss=np.median(loss),
                           ratio=np.median(gain) / np.median(loss), ci_lo=lo, ci_hi=hi, B=B, seed=SEED))
    # 2. per-seed paired comparisons
    for protocol in ("P1", "P2", "P3"):
        t = per_subject(learned, classical, protocol)
        for s in (0, 1, 2):
            pairs = {f"path_s{s} - csd": (f"net_path_s{s}", "csd"), f"voxel_s{s} - csd": (f"net_voxel_s{s}", "csd"),
                     f"path_s{s} - voxel_s{s}": (f"net_path_s{s}", f"net_voxel_s{s}")}
            for name, (a, b) in pairs.items():
                x = (t[a] - t[b]).dropna().to_numpy()
                rng = np.random.default_rng(SEED)
                lo, hi = boot_median_ci(x, rng)
                test_rows.append(dict(n_train=n_train, protocol=protocol, seed=s, contrast=name.split(" - ")[0].split("_")[0] + " - " + name.split(" - ")[1].split("_")[0],
                                      test=name, n=len(x), median=np.median(x), ci_lo=lo, ci_hi=hi,
                                      p_two_sided=wilcoxon(x).pvalue))

ratio = pd.DataFrame(ratio_rows)
tests = pd.DataFrame(test_rows)
ratio.to_csv(os.path.join(HERE, "ratio_ci.csv"), index=False, float_format="%.6g")
tests.to_csv(os.path.join(HERE, "seed_tests.csv"), index=False, float_format="%.6g")
print(ratio.round(4).to_string(index=False))
print(tests.round(4).to_string(index=False))
