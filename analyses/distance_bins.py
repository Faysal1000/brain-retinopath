"""RSI on P3 by the straight-line distance between the ends, with both nulls, and the paired differences to CSD.

Input: tractograms and scores of the separate run. Output: distance_bins.csv.
Run: python analyses/distance_bins.py
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import N_BOOT, Subject, Tract, load_ends, run_all, scored_subjects, streamline_ends, write_results
from retinopath import metrics

METHODS = {
    "reference": "REF|msmt_csd|0.7",
    "csd": "P3|csd|0.7",
    "csd8": "P3|csd8|0.7",
    "path": "P3|net100_path_s0|0.7",
}
BINS = ((0, 5), (5, 10), (10, 15), (15, 40))  # mm


def run(sid):
    subject, ends, rows = Subject(sid), load_ends("main", sid), []
    verts = subject.anat["verts"]
    for method, job in METHODS.items():
        tract = Tract(subject, *streamline_ends(ends, job))
        distance = np.linalg.norm(verts[tract.a] - verts[tract.b], axis=1)
        for name, graph in (("straight-line", None), ("geodesic", subject.graph)):
            rng = np.random.default_rng(subject.cfg.seed)  # each null starts with the same random numbers
            null = metrics.null_error(subject.anat, subject.key, tract.a, tract.b, subject.cfg, rng, graph)[0]
            for low, high in BINS:
                chosen = (distance >= low) & (distance < high)
                rsi = metrics.rsi(tract.error[chosen], null[chosen])
                rows.append(dict(sid=sid, control=method, null=name, subset=f"{low}-{high}", rsi=rsi))
    return rows


def summary(values):
    draws = np.random.default_rng(2026).choice(values, (N_BOOT, len(values)))
    low, high = np.percentile(np.median(draws, 1), [2.5, 97.5])
    return dict(n=len(values), median=np.median(values), ci_lo=low, ci_hi=high)


if __name__ == "__main__":
    table = pd.DataFrame([row for rows in run_all(run, scored_subjects(), workers=5) for row in rows])
    wide, out = table.pivot_table(index=["null", "subset", "sid"], columns="control", values="rsi"), []
    for (null, subset), rsi in wide.groupby(level=[0, 1]):
        for method in METHODS:
            out.append(dict(control=method, null=null, subset=subset) | summary(rsi[method].dropna().to_numpy()))
        for method in ("csd8", "path"):
            difference = (rsi[method] - rsi.csd).dropna().to_numpy()
            row = dict(control=f"{method} - csd", null=null, subset=subset) | summary(difference)
            out.append(row | dict(p=wilcoxon(difference).pvalue))
    write_results(pd.DataFrame(out), "distance_bins.csv")
