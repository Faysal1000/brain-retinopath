"""Share of the valid vertices of V1 to V3 that the streamlines reach on P3, mean over the area pairs.

Input: scores of the main runs (RESULTS_ROOT). Output: vertex_coverage.csv.
Run: python analyses/vertex_coverage.py
"""

import pandas as pd

from common import FODNET_RUN, N_BOOT, PAIRS, RUNS, read_scores, seed_means, write_results
from retinopath import stats

COLUMNS = [f"coverage_{pair}_{area}" for pair in PAIRS for area in pair.split("-")]


def with_coverage(table):
    return table.assign(coverage=table[COLUMNS].mean(axis=1, skipna=False))


def main():
    rows = []
    add = lambda n_train, item, *values: rows.append(
        dict(n_train=n_train, item=item) | stats.paired_test(*values, n_boot=N_BOOT)
    )
    csd = read_scores(RUNS[12], "protocols.csv").query("method == 'csd'")
    for n_train, run, variants in ((12, RUNS[12], ("path", "voxel")), (100, FODNET_RUN, ("path", "voxel", "fodnet"))):
        table = pd.concat([csd, read_scores(run, "learned.csv")])
        coverage = seed_means(with_coverage(table[table.protocol == "P3"]), "coverage", ["sid"])
        for variant in variants:
            add(n_train, variant, coverage[variant])
            add(n_train, f"{variant} - csd", coverage[variant], coverage.csd)
    add("", "csd", coverage.csd)
    reference = read_scores(RUNS[12], "h1_reference.csv").query("method == 'msmt_csd'")
    add("", "reference", with_coverage(reference).coverage)
    write_results(pd.DataFrame(rows), "vertex_coverage.csv")


if __name__ == "__main__":
    main()
