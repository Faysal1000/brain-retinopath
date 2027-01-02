"""Gain in RSI at matched streamline length, and with 5 instead of 20 surrogates per streamline.

Input: the tractograms of separate_run.py.
Output: outputs/separate_run/matched_length/, one file per subject.
Run: python analyses/matched_length.py
"""

import numpy as np

from common import NETWORKS, SEPARATE, Subject, Tract
from common import load_ends, run_all, save_rows, scored_subjects, streamline_ends, surrogate_errors
from equal_geometry import shared_weights, weighted_median
from retinopath import metrics
from score_strong_csd import joint_null

STORE = SEPARATE / "matched_length"
EDGES = [4, 6, 8, 10, 12, 15, 20, 30]  # mm
FEWER = 5  # surrogates


def length_groups(pair, length):
    return np.searchsorted([12, 13, 23], pair) * (len(EDGES) + 1) + np.digitize(length, EDGES)


def rsi_difference(first, second, null):
    """Difference in RSI at one distribution of area pair and length."""
    keep = [np.isfinite(tract.null[null]).all(1) for tract in (first, second)]
    if min(chosen.sum() for chosen in keep) < 50:
        return np.nan
    weights, scores = shared_weights(first.groups[keep[0]], second.groups[keep[1]]), []
    for tract, chosen, weight in zip((first, second), keep, weights):
        surrogates = tract.null[null][chosen]
        repeated = np.repeat(weight[:, None], surrogates.shape[1], 1)
        scores.append(1 - weighted_median(tract.error[chosen], weight) / weighted_median(surrogates, repeated))
    return scores[0] - scores[1]


def compare_methods(subject, ends):
    fewer = type(subject.cfg)({**subject.cfg, "n_null": FEWER})
    for threshold in ("0.7", "0.1"):
        for protocol in ("D12", "P3", "P2", "P1"):
            tracts = {}
            for method in ["csd", *(["csd8"] if protocol != "P1" else []), *NETWORKS]:
                tract = Tract(subject, *streamline_ends(ends, f"{protocol}|{method}|{threshold}"))
                tract.groups = length_groups(tract.pair, tract.length)
                rng = np.random.default_rng(subject.cfg.seed)
                tract.null = surrogate_errors(subject, tract, rng)
                joint_null(subject, tract, rng)  # only keeps the random numbers of the next line as in the paper
                few = surrogate_errors(subject, tract, rng, fewer)
                tract.few = {name: metrics.rsi(tract.error, null) for name, null in few.items()}
                tracts[method] = tract
            for method, tract in tracts.items():
                for other in ("csd", "csd8"):
                    if method not in ("csd", other) and other in tracts:
                        row = dict(threshold=threshold, protocol=protocol, first=method, second=other)
                        row |= {f"length_{name}": rsi_difference(tract, tracts[other], name) for name in tract.null}
                        yield row | {f"few_{name}": tract.few[name] - tracts[other].few[name] for name in tract.few}


def run(sid):
    path = STORE / f"{sid}.csv"
    if not path.exists():
        save_rows(compare_methods(Subject(sid), load_ends("main", sid)), path, sid)


if __name__ == "__main__":
    run_all(run, scored_subjects())
