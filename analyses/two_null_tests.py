"""Tests with both nulls. A difference is "established" when both have Holm p < 0.05, one sign and a median >= 0.02.

Input: scores of the main runs (RESULTS_ROOT). Output: two_null_tests.csv.
Run: python analyses/two_null_tests.py
"""

import pandas as pd

from common import CORE, FODNET_RUN, N_BOOT, NULLS, PAIRS, RUNS, SWEEPS
from common import at_fixed_mix, read_scores, rule_met, seed_mean, write_results
from retinopath import stats

CLASSICAL = ("csd+prob", "rumba", "csd_mppca", "csd_interp")
NETWORKS = ("signal", "mlp", "voxel", "path", "onestep", "noanat")


def wide(table, column, protocol):
    """One row per subject and one column per method, seeds averaged."""
    chosen = table[table.protocol == protocol].drop_duplicates(["sid", "method"])
    return chosen.groupby(["sid", "variant"])[column].agg(seed_mean).unstack("variant")


def contrast(family, null, n_train, protocol, name, first, second=None, metric="RSI"):
    labels = dict(family=family, null=null, n_train=n_train, protocol=protocol, contrast=name, metric=metric)
    return labels | stats.paired_test(first, second, n_boot=N_BOOT)


def main_contrasts(data, reference):
    """Losses of CSD, noise, gains of FODRefine and training size."""
    for null, column in NULLS.items():
        for protocol in CORE + SWEEPS:
            csd = wide(data[12], column, protocol).csd
            yield contrast("CSD loss", null, "", protocol, "reference - CSD", reference[column].reindex(csd.index), csd)
        clean = wide(data[12], column, "P2").csd
        for protocol in ("N30", "N15", "N10", "N7"):
            noisy = wide(data[12], column, protocol).csd.reindex(clean.index)
            yield contrast("noise", null, "", protocol, "CSD on P2 - CSD", clean, noisy)
        for n_train in RUNS:
            for variant in ("path", "voxel"):
                for protocol in CORE + SWEEPS:
                    scores = wide(data[n_train], column, protocol)
                    family = f"networks, {n_train}"
                    yield contrast(family, null, n_train, protocol, f"{variant} - CSD", scores[variant], scores.csd)
        for variant in ("path", "voxel"):
            for protocol in CORE:
                many, few = (wide(data[n], column, protocol)[variant] for n in (100, 12))
                name = f"{variant}, 100 - 12 training subjects"
                yield contrast("training size", null, 100, protocol, name, many, few.reindex(many.index))


def fodnet_contrasts(fodnet):
    """FOD-Net against CSD and FODRefine: RSI, ACC and path error."""
    path_error = read_scores(FODNET_RUN, "path_error.csv")
    metrics = [("RSI", null, fodnet, column) for null, column in NULLS.items()]
    for protocol in CORE:
        for metric, null, table, column in (*metrics, ("ACC", "", fodnet, "acc")):
            scores = wide(table, column, protocol)
            for other in ("csd", "voxel", "path"):
                name = f"FOD-Net - {other}"
                yield contrast("FOD-Net", null, 100, protocol, name, scores.fodnet, scores[other], metric)
    for protocol in CORE:
        scores = wide(path_error, "path_err_mm", protocol)
        for other in ("csd", "path", "voxel"):
            result = contrast("FOD-Net", "", 100, protocol, f"FOD-Net - {other}", scores.fodnet, scores[other])
            yield result | dict(metric="path error")


def method_contrasts(data, fodnet):
    """Every method against CSD on P1 to P3 and on the acquired scans."""
    for n_train in RUNS:
        for null, column in NULLS.items():
            for protocol in CORE:
                scores = wide(data[n_train], column, protocol)
                pairs = {name: (scores[name], scores.csd) for name in CLASSICAL + NETWORKS if name in scores}
                if n_train == 100:
                    scores = wide(fodnet, column, protocol)
                    pairs["fodnet"] = scores.fodnet, scores.csd
                for name, pair in pairs.items():
                    yield contrast(f"leaderboard, {n_train}", null, n_train, protocol, f"{name} - CSD", *pair)
    for dataset, file in (("HCP 7T", "external_7t.csv"), ("NSD", "external_nsd.csv")):
        if not (RUNS[12] / file).exists():  # the public scores leave out NSD
            continue
        for n_train, run in (RUNS | {100: FODNET_RUN}).items():
            table = read_scores(run, file).assign(protocol=dataset)
            for null, column in NULLS.items():
                scores = wide(table, column, dataset)
                for name in ("signal", "mlp", "fodnet", "voxel", "path"):
                    if name in scores:
                        family = f"{dataset}, {n_train}"
                        yield contrast(family, null, n_train, dataset, f"{name} - CSD", scores[name], scores.csd)


def add_verdicts(table):
    table["established"] = ""
    for _, group in table[table.metric == "RSI"].groupby(["family", "n_train", "protocol", "contrast"]):
        met = len(group) == 2 and rule_met(group.p_holm, group["median"])
        table.loc[group.index, "established"] = "yes" if met else "no"
    return table


def fixed_mix_contrasts(established, data, reference):
    """The established contrasts again, at the mix of area pairs of CSD."""
    acquired = {n: read_scores(run, "external_7t.csv") for n, run in (RUNS | {100: FODNET_RUN}).items()}
    for row in established.drop_duplicates(["protocol", "contrast", "n_train"]).itertuples():
        method = row.contrast.split(" - ")[0].split(",")[0]
        table = data[row.n_train or 12]
        if row.protocol == "HCP 7T":
            table = acquired[row.n_train].assign(protocol="HCP 7T")
        for null, stem in (("straight-line", "rsi_ree_"), ("geodesic", "rsi_ree_geodesic_")):
            score = lambda pair, name="csd", source=table, protocol=row.protocol: wide(source, stem + pair, protocol)[
                name
            ]
            first, second = lambda pair: score(pair, method), score
            if row.family == "CSD loss":
                first = lambda pair: reference[stem + pair]
            elif row.family == "noise":
                first = lambda pair: score(pair, protocol="P2")
            elif row.family == "training size":
                first, second = (lambda pair, n=n: score(pair, method, data[n]) for n in (100, 12))
            within = pd.concat({pair: first(pair) - second(pair) for pair in PAIRS}, axis=1)
            counts = pd.concat({pair: wide(table, f"n_{pair}", row.protocol).csd for pair in PAIRS}, axis=1)
            difference = at_fixed_mix(within.reindex(counts.index), counts)
            yield contrast("fixed mix", null, row.n_train, row.protocol, row.contrast, difference)


def main():
    reference = read_scores(RUNS[12], "h1_reference.csv").query("method == 'msmt_csd'").set_index("sid")
    tables = ("protocols.csv", "learned.csv", "degradation.csv")
    data = {n: pd.concat([read_scores(run, name) for name in tables]) for n, run in RUNS.items()}
    csd = data[100][(data[100].method == "csd") & data[100].protocol.isin(CORE)]
    fodnet = pd.concat([read_scores(FODNET_RUN, "learned.csv"), csd])
    rows = [*main_contrasts(data, reference), *fodnet_contrasts(fodnet), *method_contrasts(data, fodnet)]
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby("family").p.transform(stats.correct)
    table = add_verdicts(table)
    established = table[(table.established == "yes") & (table.null == "straight-line")]
    fixed = pd.DataFrame(fixed_mix_contrasts(established, data, reference))
    fixed["p_holm"] = stats.correct(fixed.p)
    write_results(pd.concat([table, add_verdicts(fixed)], ignore_index=True), "two_null_tests.csv")


if __name__ == "__main__":
    main()
