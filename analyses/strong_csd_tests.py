"""Group statistics of the separate run: super-resolved CSD, CSD, the reference and the networks, with three nulls.

"Established" as in two_null_tests.py. The columns mix_* repeat the tests at the mix of area pairs of the second method.

Input: scores of score_strong_csd.py. Output: strong_csd_tests.csv, strong_csd_levels.csv.
Run: python analyses/strong_csd_tests.py
"""

import json
from functools import partial

import numpy as np
import pandas as pd

from common import N_BOOT, PAIRS, SEPARATE, at_fixed_mix, rule_met, seed_mean, without_seed, write_results
from retinopath import stats

NULLS = {"straight-line": "straight", "geodesic": "geodesic", "joint": "joint"}
LOW = ["P2", "P3", "D32", "D12", "N30", "N15", "N10", "N7"]
REFERENCE = ("REF", "msmt_csd")
test = partial(stats.paired_test, n_boot=N_BOOT)


def read_accuracy(path):
    return json.loads(str(np.load(path)["accuracy"]))


def load_scores():
    """One row per threshold, protocol, method and subject, seeds averaged."""
    table = pd.read_csv(SEPARATE / "scores.csv.gz")
    table["variant"] = without_seed(table.method)
    keys = ["threshold", "protocol", "variant", "sid"]
    scores = table.drop(columns="method").groupby(keys).agg(seed_mean)
    for method in ("csd4", "csd6"):  # their RSI is in extra_runs.csv
        files = sorted((SEPARATE / f"tracts/order{method[3]}_3t").glob("*.npz"))
        acc = {(0.7, "D12", method, int(path.stem)): read_accuracy(path)[f"D12|{method}"][0] for path in files}
        acc = pd.Series(acc).rename_axis(keys).to_frame("acc")
        scores = pd.concat([scores, acc])
    return scores.sort_index()


def contrasts(available):
    """(family, training size, protocol, first, second) of every contrast."""
    low = [protocol for protocol in LOW if (protocol, "csd8") in available]
    yield from (("order 8 - order limit", "", protocol, "csd8", "csd") for protocol in low)
    yield from (("reference - order 8", "", protocol, "REF", "csd8") for protocol in low)
    yield from (("reference - order limit", "", protocol, "REF", "csd") for protocol in low)
    for size in (12, 35, 100):
        for family, other, protocols in (
            ("networks - order 8", "csd8", ("P2", "P3", "D12")),
            ("networks - CSD", "csd", ("P1", "P2", "P3", "D12")),
        ):
            for protocol in protocols:
                for name in ("path", "voxel", "fodnet", "signal", "mlp"):
                    if (protocol, f"net{size}_{name}") in available:
                        yield family, size, protocol, f"net{size}_{name}", other


def rsi_tests(scores):
    for threshold in (0.7, 0.1):
        one = scores.loc[threshold]
        for family, size, protocol, first, second in contrasts(set(one.index.droplevel("sid"))):
            a, b = one.loc[REFERENCE if first == "REF" else (protocol, first)], one.loc[(protocol, second)]
            labels = dict(
                threshold=threshold, family=family, n_train=size, protocol=protocol, first=first, second=second
            )
            counts = b[[f"n_{pair}" for pair in PAIRS]].set_axis(PAIRS, axis=1)
            for name, null in NULLS.items():
                within = pd.concat({pair: a[f"{null}_{pair}"] - b[f"{null}_{pair}"] for pair in PAIRS}, axis=1)
                mix = stats.paired_test(at_fixed_mix(within, counts), n_boot=2_000)
                mix = {f"mix_{key}": mix[key] for key in ("n", "median", "p")}
                yield labels | dict(null=name) | test(a[f"rsi_{null}"], b[f"rsi_{null}"]) | mix


def acc_tests(scores):
    methods = ["csd8", *(f"net100_{name}" for name in ("path", "voxel", "fodnet", "signal", "mlp"))]
    jobs = [(protocol, method) for protocol in ("P2", "P3", "D12") for method in methods]
    for protocol, first in jobs + [("D12", "csd4"), ("D12", "csd6")]:
        acc, base = (scores.loc[(0.7, protocol, method)].acc for method in (first, "csd"))
        labels = dict(threshold=0.7, family="ACC", n_train="", protocol=protocol, first=first, second="csd", null="")
        yield labels | test(acc, base.reindex(acc.index))


def add_verdicts(table):
    """Holm correction within each family, separately for the joint null, and the decision rule."""
    table["joint"] = table.null == "joint"
    families = table.groupby(["threshold", "family", "n_train", "joint"])
    table["p_holm"], table["mix_p_holm"] = (families[p].transform(stats.correct) for p in ("p", "mix_p"))
    table["established"], table["mix_established"] = "", ""
    keys = ["threshold", "family", "n_train", "protocol", "first", "second"]
    for _, group in table[~table.joint & (table.family != "ACC")].groupby(keys):
        for prefix in ("", "mix_"):
            met = rule_met(group[f"{prefix}p_holm"], group[f"{prefix}median"])
            table.loc[group.index, f"{prefix}established"] = "yes" if met else "no"
    return table.drop(columns="joint")


def levels(scores):
    """Group medians of every method."""
    counts = scores[[f"n_{pair}" for pair in PAIRS]]
    scores = scores.assign(
        scored_share=scores.n_scored / scores.n_v1v3, **{"share_V1-V2": counts["n_V1-V2"] / counts.sum(axis=1)}
    )
    columns = ["rsi_straight", "rsi_geodesic", "rsi_joint", "acc", "n_v1v3", "scored_share"]
    columns += ["straight_share", "geodesic_share", "joint_share", "length_mm", "share_V1-V2"]
    return scores.groupby(level=["threshold", "protocol", "variant"])[columns].median().reset_index()


if __name__ == "__main__":
    table = load_scores()
    write_results(add_verdicts(pd.DataFrame([*rsi_tests(table), *acc_tests(table)])), "strong_csd_tests.csv")
    write_results(levels(table), "strong_csd_levels.csv")
