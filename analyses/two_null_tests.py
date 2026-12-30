"""Both-null tests of the benchmark, each family Holm-corrected over both nulls.

A contrast counts as established only when, under both nulls (surrogates matched by straight-line distance and by distance along the
white surface), it is significant, has the same sign and a median of at least 0.02. The minimum exceeds the largest same-sign change
that known_connections.py finds without a change in retinotopic order (0.019). All tests are two-sided Wilcoxon signed-rank tests over subjects, from the stored
per-subject scores; network scores are averaged over training seeds within a subject.

  leaderboard     every method - CSD on P1-P3 (four classical methods and every learned method trained at that size: 60, 36 and 54 tests
                  at 12, 35 and 100 training subjects)
  CSD loss        reference - CSD on the 12 protocols (24 tests)
  networks        FODRefine-path and FODRefine-voxel - CSD on the 12 protocols (48 tests per training size)
  training size   100 - 12 training subjects, both variants, P1-P3 (12 tests)
  noise           CSD on P2 - CSD on N30, N15, N10 and N7, which add noise to P2 (8 tests)
  FOD-Net         FOD-Net against CSD, FODRefine-voxel and FODRefine-path on P1-P3 in RSI (both nulls), ACC and path error (36 tests)
  acquired        every network - CSD on the HCP 7T diffusion scans (n = 40; 8, 4 and 10 tests at 12, 35 and 100 training subjects)
                  and on NSD (n = 8, same numbers)
  fixed mix       every contrast that is established in the families above, repeated at the mix of area pairs of the baseline: mean of the
                  within-pair differences, weighted by the share of each pair among the streamlines of CSD with valid pRF ends
Output: analyses/two_null_tests.csv. Run: python two_null_tests.py (project .venv; RESULTS_ROOT as in geodesic_null.py)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RESULTS_ROOT", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from retinopath import stats as S  # noqa: E402

RES = {12: os.path.join(ROOT, "run", "results"), 35: os.path.join(ROOT, "outputs_train35", "results"),
       100: os.path.join(ROOT, "outputs_train100", "results")}
MINIMUM = 0.02
NULLS = {"straight-line": "rsi_ree_all", "geodesic": "rsi_ree_geodesic_all"}
CLINICAL = ["P1", "P2", "P3"]
PROTOCOLS = CLINICAL + ["D64", "D32", "D12", "V20", "V25", "N30", "N15", "N10", "N7"]
rows = []


def scores(folder, *names):
    frame = pd.concat([pd.read_csv(os.path.join(folder, n)) for n in names])
    frame["variant"] = frame.method.str.extract(r"net_(.*)_s\d+")[0].fillna(frame.method)
    return frame


def wide(frame, column, protocol):
    x = frame[frame.protocol == protocol].drop_duplicates(["sid", "method"])
    return x.groupby(["sid", "variant"])[column].agg(lambda v: v.mean(skipna=False)).unstack("variant")


def add(family, null, n_train, protocol, contrast, metric, a, b):
    rows.append(dict(family=family, null=null, n_train=n_train, protocol=protocol, contrast=contrast, metric=metric, **S.paired_test(a, b, n_boot=10_000)))


reference = pd.read_csv(os.path.join(RES[12], "h1_reference.csv")).query("method == 'msmt_csd'").set_index("sid")
data = {n: scores(folder, "protocols.csv", "learned.csv", "degradation.csv") for n, folder in RES.items()}
for null, column in NULLS.items():
    for protocol in PROTOCOLS:
        w = wide(data[12], column, protocol)
        add("CSD loss", null, "", protocol, "reference - CSD", "RSI", reference[column].reindex(w.index), w.csd)
    clean = wide(data[12], column, "P2").csd
    for protocol in ("N30", "N15", "N10", "N7"):
        add("noise", null, "", protocol, "CSD on P2 - CSD", "RSI", clean, wide(data[12], column, protocol).csd.reindex(clean.index))
    for n in RES:
        for variant in ("path", "voxel"):
            for protocol in PROTOCOLS:
                w = wide(data[n], column, protocol)
                add(f"networks, {n}", null, n, protocol, f"{variant} - CSD", "RSI", w[variant], w.csd)
    for variant in ("path", "voxel"):
        for protocol in CLINICAL:
            many, few = wide(data[100], column, protocol)[variant], wide(data[12], column, protocol)[variant]
            add("training size", null, 100, protocol, f"{variant}, 100 - 12 training subjects", "RSI", many, few.reindex(many.index))

fod = pd.concat([scores(os.path.join(ROOT, "fodnet_train100", "results"), "learned.csv"),
                 data[100][(data[100].method == "csd") & data[100].protocol.isin(CLINICAL)]])
published = pd.read_csv(os.path.join(HERE if os.path.exists(os.path.join(HERE, "fodnet_tests.csv")) else os.path.join(ROOT, "analyses"), "fodnet_tests.csv"))
for protocol in CLINICAL:
    for metric, null, column in (("RSI", "straight-line", NULLS["straight-line"]), ("RSI", "geodesic", NULLS["geodesic"]), ("ACC", "", "acc")):
        w = wide(fod, column, protocol)
        for other in ("csd", "voxel", "path"):
            add("FOD-Net", null, 100, protocol, f"FOD-Net - {other}", metric, w.fodnet, w[other])
path_error = published[published.analysis.str.startswith("FOD-Net, 100") & ~published.metric.isin(["RSI", "ACC"])]
for _, r in path_error.iterrows():
    rows.append(dict(family="FOD-Net", null="", n_train=100, metric="path error", **{k: r[k] for k in ("protocol", "contrast", "n", "median", "hodges_lehmann", "rank_biserial", "p", "ci_lo", "ci_hi")}))

METHODS = ("csd+prob", "rumba", "csd_mppca", "csd_interp", "signal", "mlp", "voxel", "path", "onestep", "noanat")
for n in RES:
    for null, column in NULLS.items():
        for protocol in CLINICAL:
            w = wide(data[n], column, protocol)
            for method in (m for m in METHODS if m in w):
                add(f"leaderboard, {n}", null, n, protocol, f"{method} - CSD", "RSI", w[method], w.csd)
            if n == 100:
                f = wide(fod, column, protocol)
                add(f"leaderboard, {n}", null, n, protocol, "fodnet - CSD", "RSI", f.fodnet, f.csd)

for dataset, name in (("HCP 7T", "external_7t.csv"), ("NSD", "external_nsd.csv")):
    for n, folder in {12: RES[12], 35: RES[35], 100: os.path.join(ROOT, "fodnet_train100", "results")}.items():
        acquired = scores(folder, name)
        for null, column in NULLS.items():
            w = acquired.groupby(["sid", "variant"])[column].agg(lambda v: v.mean(skipna=False)).unstack("variant")
            for method in ("signal", "mlp", "fodnet", "voxel", "path"):
                if method in w:
                    add(f"{dataset}, {n}", null, n, dataset, f"{method} - CSD", "RSI", w[method], w.csd)

out = pd.DataFrame(rows)
for family, group in out.groupby("family"):
    assert len(group) == {"CSD loss": 24, "training size": 12, "noise": 8, "FOD-Net": 36, "leaderboard, 12": 60, "leaderboard, 35": 36, "leaderboard, 100": 54, **{f"{d}, {n}": k for d in ("HCP 7T", "NSD") for n, k in ((12, 8), (35, 4), (100, 10))}}.get(family, 48), (family, len(group))
    out.loc[group.index, "p_holm"] = S.correct(group.p, "holm")
out["established"] = ""


def verdicts(frame):
    for key, group in frame[frame.metric == "RSI"].groupby(["family", "n_train", "protocol", "contrast"]):
        both = len(group) == 2 and (group.p_holm < 0.05).all() and np.sign(group["median"]).nunique() == 1 and group["median"].abs().min() >= MINIMUM
        frame.loc[group.index, "established"] = "yes" if both else "no"


verdicts(out)

# the established contrasts at a fixed mix of area pairs
PAIRS = ("V1-V2", "V2-V3", "V1-V3")
acquired = {12: scores(RES[12], "external_7t.csv"), 35: scores(RES[35], "external_7t.csv"), 100: scores(os.path.join(ROOT, "fodnet_train100", "results"), "external_7t.csv")}


def fixed_mix(minuend, subtrahend, counts):
    """minuend, subtrahend: scores within each pair (callable: pair -> Series by subject); counts: streamlines of the baseline per pair."""
    counts = pd.concat({pair: counts(pair) for pair in PAIRS}, axis=1)
    within = pd.concat({pair: minuend(pair) - subtrahend(pair) for pair in PAIRS}, axis=1).reindex(counts.index)
    return (within * counts.div(counts.sum(axis=1), axis=0)).sum(axis=1, skipna=False).where(within.notna().all(axis=1))


chosen, rows = out[(out.established == "yes") & (out.null == "straight-line")], []
seen = set()
for r in chosen.itertuples():
    method = r.contrast.split(" - ")[0].split(",")[0]
    if (r.protocol, r.contrast, r.n_train) in seen:  # the same contrast in two families
        continue
    seen.add((r.protocol, r.contrast, r.n_train))
    for null, stem in (("straight-line", "rsi_ree_"), ("geodesic", "rsi_ree_geodesic_")):
        table = acquired[r.n_train].assign(protocol="HCP 7T") if r.protocol == "HCP 7T" else data[r.n_train or 12]
        csd = lambda pair, protocol=r.protocol: wide(table, stem + pair, protocol).csd  # noqa: E731
        counts = lambda pair: wide(table, "n_" + pair, r.protocol).csd  # noqa: E731
        if r.family == "CSD loss":
            d = fixed_mix(lambda pair: reference[stem + pair], csd, counts)
        elif r.family == "noise":
            d = fixed_mix(lambda pair: csd(pair, "P2"), csd, counts)
        elif r.family == "training size":
            d = fixed_mix(lambda pair: wide(data[100], stem + pair, r.protocol)[method], lambda pair: wide(data[12], stem + pair, r.protocol)[method], counts)
        else:
            d = fixed_mix(lambda pair: wide(table, stem + pair, r.protocol)[method], csd, counts)
        rows.append(dict(family="fixed mix", null=null, n_train=r.n_train, protocol=r.protocol, contrast=r.contrast, metric="RSI", **S.paired_test(d, n_boot=10_000)))
again = pd.DataFrame(rows)
again["p_holm"], again["established"] = S.correct(again.p, "holm"), ""
verdicts(again)
out = pd.concat([out, again], ignore_index=True)
out.to_csv(os.path.join(os.environ.get("ANALYSES_OUT", HERE), "two_null_tests.csv"), index=False)
