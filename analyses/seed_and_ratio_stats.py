"""Recovery ratio of FODRefine-path on P3 with its confidence interval, and tests for each training seed on P1 to P3.

Input: scores of the main runs (RESULTS_ROOT). Output: ratio_ci.csv, seed_tests.csv.
Run: python analyses/seed_and_ratio_stats.py
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import CORE, N_BOOT, RUNS, read_scores, recovery_ratio, write_results

SEED = 2026


def rsi_by_method(run, protocol):
    """One row per subject; the seeds stay separate."""
    table = pd.concat([read_scores(run, "protocols.csv"), read_scores(run, "learned.csv")])
    table = table[table.protocol == protocol]
    scores = table.pivot(index="sid", columns="method", values="rsi_ree_all")
    return scores.loc[table.sid.unique()]  # the order of the file fixes the bootstrap samples


def seed_test(difference):
    difference = difference.dropna().to_numpy()
    sample = np.random.default_rng(SEED).integers(0, len(difference), (N_BOOT, len(difference)))
    low, high = np.percentile(np.median(difference[sample], axis=1), [2.5, 97.5])
    result = dict(n=len(difference), median=np.median(difference), ci_lo=low, ci_hi=high)
    return result | dict(p_two_sided=wilcoxon(difference).pvalue)


def main():
    ratios, tests = [], []
    for n_train, run in RUNS.items():
        reference = read_scores(run, "h1_reference.csv").query("method == 'msmt_csd'").set_index("sid").rsi_ree_all
        scores = rsi_by_method(run, "P3")
        path = scores[[f"net_path_s{seed}" for seed in range(3)]].mean(axis=1)
        scores = pd.DataFrame({"path": path, "csd": scores.csd, "reference": reference}).dropna()
        ratio = recovery_ratio(scores.path - scores.csd, scores.reference - scores.csd)
        ratios.append(dict(n_train=n_train, protocol="P3", n=len(scores)) | ratio | dict(B=N_BOOT, seed=SEED))
        for protocol in CORE:
            scores = rsi_by_method(run, protocol)
            for seed in range(3):
                for first, second in (("path", "csd"), ("voxel", "csd"), ("path", "voxel")):
                    a, b = f"{first}_s{seed}", second if second == "csd" else f"{second}_s{seed}"
                    difference = scores[f"net_{a}"] - scores[b if b == "csd" else f"net_{b}"]
                    labels = dict(n_train=n_train, protocol=protocol, seed=seed)
                    labels |= dict(contrast=f"{first} - {second}", test=f"{a} - {b}")
                    tests.append(labels | seed_test(difference))
    write_results(pd.DataFrame(ratios), "ratio_ci.csv", float_format="%.6g")
    write_results(pd.DataFrame(tests), "seed_tests.csv", float_format="%.6g")


if __name__ == "__main__":
    main()
