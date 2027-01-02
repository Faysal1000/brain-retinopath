"""Scores of the further runs of separate_run.py, and their group statistics.

  <run>   RSI with three nulls and the comparison at equal geometry, in outputs/separate_run/extra/<run>/
  stats   medians, confidence intervals and Holm-corrected tests, in extra_runs.csv

Run: python analyses/score_extra_runs.py <one of RUNS> | stats
"""

import sys
from functools import partial

import numpy as np
import pandas as pd

from common import N_BOOT, PAIRS, SEPARATE, Subject
from common import (
    at_fixed_mix,
    load_ends,
    read_folder,
    rsi_scores,
    run_all,
    save_rows,
    seed_mean,
    streamline_ends,
    surrogate_errors,
)
from common import without_seed, write_results
from equal_geometry import grouped, reduction
from retinopath import metrics, stats
from score_strong_csd import joint_null

STORE = SEPARATE / "extra"
RUNS = ["threshold", "7t", "order4_3t", "order4_7t", "order6_3t", "order6_7t"]
RUNS += ["order6_3t_P2", "order6_3t_P3", "order6_7t_D32", "second_set"]
FAMILIES = {"straight": "nulls", "geodesic": "nulls", "straight mix": "nulls mix", "geodesic mix": "nulls mix"}
test = partial(stats.paired_test, n_boot=N_BOOT)


def baselines(run, method):
    """Methods that `method` is compared with; the runs with order 4 or 6 add only comparisons with that order."""
    if run == "second_set":
        return () if method == "csd" else ("csd",) if method.startswith("csd") else ("csd", "csd4", "csd6", "csd8")
    if run.startswith("order"):
        tested = f"csd{run[5]}"
        return {"csd": (), tested: ("csd",)}.get(method, (tested,))
    return {"csd": (), "csd8": ("csd",)}.get(method, ("csd", "csd8"))


def tractograms(run, sid):
    """{protocol|method|threshold|name: values}, with the earlier tractograms to compare with."""
    stored = load_ends(run, sid)
    ends = {name: stored[name] for name in stored if "|" in name}
    if run.startswith("order"):
        _, scan, protocol = (run + "_D12").split("_")[:3]
        wanted = f"{protocol}|csd", f"{protocol}|net100"
    elif run == "threshold":
        scan, methods = "3t", ("csd", "csd8", "net100_path_s0")
        wanted = tuple(f"{p}|{m}|{t}|" for p in ("P3", "D12") for m in methods for t in ("0.1", "0.7"))
    else:
        return ends
    earlier = load_ends("main" if scan == "3t" else "7t", sid)
    return {name: earlier[name] for name in earlier if name.startswith(wanted)} | ends


def score(run, sid):
    path = STORE / run / f"{sid}.csv"
    if path.exists():
        return
    subject, ends = Subject(sid, "7t" if "7t" in run else "3t"), tractograms(run, sid)
    rows, tracts = [], {}
    for job in sorted({name.rsplit("|", 1)[0] for name in ends}):
        protocol, method, threshold = job.split("|")
        tract = tracts[protocol, threshold, method] = grouped(subject, *streamline_ends(ends, job))
        rsi = rsi_scores(tract, surrogate_errors(subject, tract))
        row = dict(part="level", protocol=protocol, threshold=float(threshold), first=method, n=len(tract.a))
        row |= dict(length=float(np.median(tract.length)), straight=rsi["straight_all"], geodesic=rsi["geodesic_all"])
        row["joint"] = metrics.rsi(tract.error, joint_null(subject, tract))
        row |= {f"n {pair}": int((tract.pair == code).sum()) for code, pair in metrics.PAIRS.items()}
        row |= {f"{null} {pair}": rsi[f"{null}_{pair}"] for null in ("straight", "geodesic") for pair in PAIRS}
        rows.append(row)
    for (protocol, threshold, method), tract in tracts.items():
        for other in baselines(run, method):
            if (protocol, threshold, other) in tracts:
                second = tracts[protocol, threshold, other]
                row = dict(part="equal geometry", protocol=protocol, threshold=float(threshold))
                row |= dict(first=method, second=other, border=reduction(tract, second, "border")[0])
                row["base"], row["overlap"] = reduction(tract, second)
                rows.append(row)
    save_rows(rows, path, sid)


def run_rows(run, table):
    """Medians of every method, and its differences to the baselines."""
    measures = ["straight", "geodesic", "joint", "length"]
    columns = measures + [f"{name} {pair}" for name in ("n", "straight", "geodesic") for pair in PAIRS]
    keys = ["protocol", "threshold", "first"]
    level = table[table.part == "level"].groupby([*keys, "sid"])[columns].agg(seed_mean)
    for (protocol, threshold, method), scores in level.groupby(level=keys):
        labels = dict(run=run, part="level", protocol=protocol, threshold=threshold, first=method)
        scores = scores.droplevel(keys)
        for measure in measures:
            values = scores[measure]
            yield labels | dict(measure=measure, n=values.notna().sum(), median=values.median())
        for other in baselines(run, method):
            if (protocol, threshold, other) not in level.index.droplevel("sid"):
                continue
            base, labels = level.loc[(protocol, threshold, other)], labels | dict(part="difference", second=other)
            for measure in ("straight", "geodesic", "joint"):
                yield labels | dict(measure=measure) | test(scores[measure] - base[measure])
            counts = base[[f"n {pair}" for pair in PAIRS]].set_axis(PAIRS, axis=1)
            for null in ("straight", "geodesic"):
                within = {pair: scores[f"{null} {pair}"] - base[f"{null} {pair}"] for pair in PAIRS}
                yield labels | dict(measure=f"{null} mix") | test(at_fixed_mix(pd.concat(within, axis=1), counts))


def equal_geometry_effects(table):
    keys = ["protocol", "threshold", "first", "second", "sid"]
    return table[table.part == "equal geometry"].groupby(keys)[["base", "border"]].agg(seed_mean)


def same_subjects(effects):
    """12 directions in the 40 subjects with 7T scans: D12, 7T minus D12, and the second set of directions minus D12."""
    main = read_folder(SEPARATE / "equal_geometry").query("part == 'methods' and protocol == 'D12'")
    main = main[main["first"].str.startswith(("csd8", "net100"))].assign(part="equal geometry")
    main["first"] = without_seed(main["first"])
    unstacked = lambda table: table.base.unstack("sid")
    at_3t = pd.concat(map(unstacked, (equal_geometry_effects(main), effects["order4_3t"], effects["order6_3t"])))
    at_7t = pd.concat([unstacked(effects[run]) for run in ("7t", "order4_7t", "order6_7t")]).loc[["D12"]]
    second_set = unstacked(effects["second_set"])
    for contrast, values in at_7t.iterrows():
        labels = dict(zip(("protocol", "threshold", "first", "second"), contrast)) | dict(part="difference")
        same = at_3t.loc[contrast].reindex(values.index)
        compared = {"D12 in the 40 subjects": same, "7T - D12": values - same}
        if contrast in second_set.index:
            compared["second set - D12"] = second_set.loc[contrast].reindex(values.index) - same
        for run, difference in compared.items():
            yield labels | dict(run=run, measure="base") | test(difference)


def group_statistics():
    rows, effects = [], {}
    for run in RUNS:
        table = read_folder(STORE / run)
        table["first"] = without_seed(table["first"])
        rows += run_rows(run, table)
        effects[run] = equal_geometry_effects(table)
        for (protocol, threshold, first, second), values in effects[run].groupby(level=[0, 1, 2, 3]):
            labels = dict(run=run, part="difference", protocol=protocol, threshold=threshold)
            for measure in ("base", "border"):
                rows.append(labels | dict(first=first, second=second, measure=measure) | test(values[measure]))
    out = pd.DataFrame([*rows, *same_subjects(effects)])
    out["family"] = out.measure.replace(FAMILIES)
    differences = out[out.part == "difference"].groupby(["run", "threshold", "second", "family"])
    out["p_holm"] = differences.p.transform(stats.correct)
    write_results(out, "extra_runs.csv")


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        group_statistics()
    else:
        name = sys.argv[1]
        run_all(partial(score, name), sorted(path.stem for path in (SEPARATE / f"tracts/{name}").glob("*.npz")))
