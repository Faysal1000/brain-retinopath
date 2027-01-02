"""Scores with the person's own pRF map and with the maps of five other test subjects.

  3t | 7t   RSI and the comparison at equal geometry, in outputs/separate_run/own_map/<scan>/
  stats     own_map.csv

Run: python analyses/own_map.py 3t | 7t | stats
"""

import sys
from functools import partial

import numpy as np
import pandas as pd

from common import N_BOOT, NETWORKS, SEPARATE, Subject
from common import load_ends, other_maps, read_folder, rsi_scores, run_all, save_rows, streamline_ends
from common import subject_list, surrogate_errors, without_seed, write_results
from equal_geometry import grouped, reduction
from retinopath import stats

STORE, PROTOCOLS = SEPARATE / "own_map", {"3t": ("P3", "D12"), "7t": ("D12",)}
SOURCES = {"3t": ("main", "order4_3t", "order6_3t", "order6_3t_P3"), "7t": ("7t", "order4_7t", "order6_7t")}
CLASSICAL = ["csd", "csd4", "csd6", "csd8"]
NULL_NAMES = ["straight", "geodesic"]
test = partial(stats.paired_test, n_boot=N_BOOT)


def load_jobs(scan, sid):
    """{(protocol, method): streamline ends} at a sampling threshold of 0.7."""
    jobs = [("REF", "msmt_csd")] if scan == "3t" else []
    jobs += [(protocol, method) for protocol in PROTOCOLS[scan] for method in CLASSICAL + NETWORKS]
    sources, found = [load_ends(run, sid) for run in SOURCES[scan]], {}
    for protocol, method in jobs:
        for source in sources:
            if f"{protocol}|{method}|0.7|a" in source:
                found[protocol, method] = streamline_ends(source, f"{protocol}|{method}|0.7")
    return found


def run(scan, sid):
    path = STORE / scan / f"{sid}.csv"
    if path.exists():
        return
    subject, jobs, rows = Subject(sid, scan), load_jobs(scan, sid), []
    for owner, key in ({"own": subject.key} | other_maps(subject)).items():
        tracts = {job: grouped(subject, *ends, key=key) for job, ends in jobs.items()}
        for (protocol, method), tract in tracts.items():
            rsi = rsi_scores(tract, surrogate_errors(subject, tract))
            row = dict(part="level", protocol=protocol, owner=owner, first=method)
            rows.append(row | {null: rsi[f"{null}_all"] for null in NULL_NAMES})
            for other in CLASSICAL[: CLASSICAL.index(method)] if method in CLASSICAL else CLASSICAL:
                if (protocol, other) in tracts:
                    row = dict(part="equal geometry", protocol=protocol, owner=owner, first=method, second=other)
                    rows.append(row | dict(equal=reduction(tract, tracts[protocol, other])[0]))
    save_rows(rows, path, sid)


def group_rows(scan):
    table = read_folder(STORE / scan)
    table["map"] = np.where(table.owner == "own", "own", "other")
    table["first"] = without_seed(table["first"])  # the means below run over seeds and maps
    level = table[table.part == "level"].melt(["protocol", "map", "first", "sid"], NULL_NAMES, "measure")
    level = level.groupby(["protocol", "measure", "first", "map", "sid"]).value.mean().unstack("map")
    effect = table[table.part == "equal geometry"]
    effect = effect.groupby(["protocol", "first", "second", "map", "sid"]).equal.mean().unstack("map")
    for (protocol, first, second), values in effect.groupby(level=[0, 1, 2]):
        values = values.dropna()
        labels = dict(scan=scan, protocol=protocol, measure="equal", first=first, second=second)
        yield labels | dict(map="own") | test(values.own)
        yield labels | dict(map="other") | test(values.other)
        yield labels | dict(map="own - other") | test(values.own - values.other)
    for (protocol, measure, first), values in level.groupby(level=[0, 1, 2]):
        values = values.dropna()
        row = dict(scan=scan, protocol=protocol, measure=f"{measure} level", first=first, map="own - other")
        medians = dict(own=values.own.median(), other=values.other.median())
        yield row | test(values.own - values.other) | medians


def group_statistics():
    out = pd.DataFrame([row for scan in PROTOCOLS for row in group_rows(scan)])
    networks = out[out["first"].str.startswith("net") & out.second.notna()]
    out["p_holm"] = networks.groupby(["scan", "protocol", "measure", "second", "map"]).p.transform(stats.correct)
    write_results(out, "own_map.csv")


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        group_statistics()
    else:
        scan = sys.argv[1]
        run_all(partial(run, scan), sorted(subject_list("test" if scan == "3t" else "t7")))
