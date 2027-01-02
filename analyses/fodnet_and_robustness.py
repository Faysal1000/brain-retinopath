"""FOD-Net on acquired scans and its recovery, H2 with other minimum losses, and the share of scored streamlines.

Input: scores of the main runs (RESULTS_ROOT).
Output: fodnet_acquired.csv, fodnet_recovery.csv, h2_threshold.csv, scored_share.csv.
Run: python analyses/fodnet_and_robustness.py
"""

from functools import partial

import pandas as pd

from common import CORE, FODNET_RUN, N_BOOT, RUNS
from common import read_scores, recovery, recovery_ratio, seed_means, write_results
from retinopath import stats

test = partial(stats.paired_test, n_boot=N_BOOT)


def acquired_tests():
    """FOD-Net against CSD and FODRefine-path on the acquired scans."""
    rows = []
    for dataset, file in (("HCP 7T", "external_7t.csv"), ("NSD", "external_nsd.csv")):
        if not (FODNET_RUN / file).exists():  # the public scores leave out NSD
            continue
        scores = seed_means(read_scores(FODNET_RUN, file), "rsi_ree_all")
        for other in ("csd", "path"):
            rows.append(dict(dataset=dataset, contrast=f"FOD-Net - {other}") | test(scores.fodnet, scores[other]))
    return pd.DataFrame(rows)


def fodnet_recovery(acc, rsi, reference):
    """Recovery ratio on P3 and H2 for the networks trained on 100 subjects."""
    rows = []
    for variant in ("fodnet", "path", "voxel"):
        scores = rsi.xs("P3", level="protocol")[[variant, "csd"]].assign(reference=reference).dropna()
        ratio = recovery_ratio(scores[variant] - scores.csd, scores.reference - scores.csd)
        shares = recovery(acc, rsi, reference, variant).groupby(level="sid").median()
        h2 = test(shares.acc, shares.rsi, "greater")
        medians = dict(rec_acc_median=shares.acc.median(), rec_rsi_median=shares.rsi.median())
        result = dict(h2_n=len(shares)) | medians | dict(h2_diff_median=h2["median"], h2_p_one_sided=h2["p"])
        rows.append(dict(n_train=100, method=variant, protocol="P3", n=len(scores)) | ratio | result)
    return pd.DataFrame(rows)


def h2_threshold(table, reference):
    """H2 for FODRefine-voxel, trained on 12 subjects, with other minimum losses."""
    rows, acc, rsi = [], seed_means(table, "acc"), seed_means(table, "rsi_ree_all")
    for minimum in (0.01, 0.02, 0.03, 0.05):
        cells = recovery(acc, rsi, reference, "voxel", minimum)
        shares = cells.groupby(level="sid").median()
        counts = dict(min_rsi_loss=minimum, cells_dropped=len(rsi) - len(cells), cells=len(rsi))
        rows.append(counts | test(shares.acc, shares.rsi, "greater"))
    return pd.DataFrame(rows)


def scored_share(classical, learned, reference):
    """Share of the V1-V3 streamlines with two valid ends."""
    tables = (classical, learned.assign(method="FODRefine-" + learned.variant), reference.assign(protocol="REF"))
    rows = []
    for table in tables:
        for (protocol, method), group in table.assign(share=table.n_all / table.n_pairs).groupby(
            ["protocol", "method"]
        ):
            share = group.groupby("sid").share.mean()
            quartiles = dict(q1=share.quantile(0.25), q3=share.quantile(0.75))
            rows.append(dict(protocol=protocol, method=method, n=len(share), median_share=share.median()) | quartiles)
    return pd.DataFrame(rows)


def main():
    reference = read_scores(RUNS[12], "h1_reference.csv")
    reference_rsi = reference[reference.method == "msmt_csd"].set_index("sid").rsi_ree_all
    classical = read_scores(RUNS[12], "protocols.csv")
    classical = classical[classical.protocol.isin(CORE)]
    csd = classical[classical.method == "csd"]
    scores = pd.concat([read_scores(FODNET_RUN, "learned.csv"), csd])
    acc, rsi = seed_means(scores, "acc"), seed_means(scores, "rsi_ree_all")
    write_results(acquired_tests(), "fodnet_acquired.csv")
    write_results(fodnet_recovery(acc, rsi, reference_rsi), "fodnet_recovery.csv")
    learned = read_scores(RUNS[12], "learned.csv")
    write_results(h2_threshold(pd.concat([learned, csd]), reference_rsi), "h2_threshold.csv")
    write_results(scored_share(classical, learned, reference), "scored_share.csv")


if __name__ == "__main__":
    main()
