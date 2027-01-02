"""Tractograms without directional information, scored with both nulls, and their distance from the methods.

  run     tracks and scores every test subject, in outputs/analyses/uninformative_tracking/
  stats   uninformative_tracking.csv; also needs the scores of the main runs (RESULTS_ROOT)

Run: python analyses/uninformative_tracking.py run | stats
"""

import json
import sys
from functools import partial

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from common import FODNET_RUN, N_BOOT, NULLS, RESULTS, RUNS, Subject, Tract
from common import read_scores, run_all, seed_mean, surrogate_errors, subject_list
from common import write_results
from retinopath import metrics, stats
from retinopath.core import save_json
from retinopath.pipeline import proximity_tract
from retinopath.recon import sh_matrix
from retinopath.track import area_pairs, endpoints, make_seeds, run_tracking

STORE = RESULTS / "uninformative_tracking"
TRACKED, REALIZATIONS = {"random": 0, "noprior": 1, "smooth": 3}, 5  # index of the random numbers
SMOOTHING = 3.0  # SD of the Gaussian that smooths the random directions (voxels of 1.25 mm)
BINS = ((0, 5), (5, 10), (10, 15), (15, 40))  # straight-line distance between the two ends (mm)
FEWER = 5  # surrogates in the check with fewer surrogates per streamline
MINIMUM = 20  # streamlines needed for an RSI


def lobe(directions, orders=8, smoothing=0.01):
    """SH coefficients (n, 45) of a symmetric lobe along each unit vector."""
    degree = np.concatenate([[order] * (2 * order + 1) for order in range(0, 9, 2)])
    weights = np.where(degree <= orders, np.exp(-smoothing * degree * (degree + 1)), 0)
    return sh_matrix(directions, 8) * weights


def orientations(kind, subject, rng):
    """fODFs with random, smooth random or no preferred directions."""
    anat = subject.anat
    mask = anat["pve"][0] > subject.cfg.wm_mask_thr
    sh = np.zeros((45,) + mask.shape, np.float32)
    if kind == "smooth":
        directions = [gaussian_filter(rng.normal(size=mask.shape), SMOOTHING)[mask] for _ in range(3)]
        directions = np.stack(directions, 1)
    else:
        directions = rng.normal(size=(int(mask.sum()), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    if kind in ("random", "smooth"):
        sh[:, mask] = lobe(directions).T
        return sh
    flat = 0.02 * lobe(directions, orders=2)
    flat[:, 0] = 1 / (2 * np.sqrt(np.pi))
    sh[:, mask] = flat.T
    return sh


def tracked(kind, subject, realizations=REALIZATIONS):
    """V1-V3 streamlines of all realizations: lower-area end, higher-area end, area pair, length (mm)."""
    cfg, anat, index, parts = subject.cfg, subject.anat, TRACKED[kind], []
    seeds, _ = make_seeds(anat, cfg, cfg.seed)
    for number in range(realizations):
        sh = orientations(kind, subject, np.random.default_rng([cfg.seed, index, number, int(subject.sid)]))
        seed = cfg.seed + 100 * number + 1000 * index
        ends = endpoints(run_tracking(sh, anat["affine"], anat["pve"], seeds, cfg, seed, 1, "pft"), anat, cfg)
        lower, higher, pair, keep = area_pairs(ends, anat)
        parts.append((lower, higher, pair, ends["length"][keep]))
    return [np.concatenate(part) for part in zip(*parts)]


def near_surface(subject, scale=5.0, reach=30.0):
    """The proximity-only control with partners drawn by distance along the surface."""
    anat, count, rng = subject.anat, subject.cfg.seeds_per_vertex, np.random.default_rng(subject.cfg.seed)
    roi = subject.graph.roi
    area, hemi = anat["area"][roi], anat["hemi"][roi]
    distance = subject.graph.table(roi, roi)
    allowed = (area[:, None] != area) & (hemi[:, None] == hemi) & (distance <= reach)
    first, second = [], []
    for row, vertex in enumerate(roi):
        candidates = np.flatnonzero(allowed[row])
        if len(candidates):
            weights = np.exp(-distance[row, candidates] / scale)
            first += [vertex] * count
            second += list(roi[rng.choice(candidates, count, p=weights / weights.sum())])
    first, second = np.array(first, int), np.array(second, int)
    swap = anat["area"][first] > anat["area"][second]
    lower, higher = np.where(swap, second, first), np.where(swap, first, second)
    length = np.linalg.norm(anat["verts"][lower] - anat["verts"][higher], axis=1)
    return lower, higher, anat["area"][lower] * 10 + anat["area"][higher], length


def control(kind, subject, realizations=REALIZATIONS):
    if kind == "near_surface":
        return near_surface(subject)
    if kind == "near_straight":
        tract = proximity_tract(subject.anat, subject.cfg)
        return [tract[name] for name in ("a", "b", "pair", "length")]
    return tracked(kind, subject, realizations)


def score(subject, ends):
    """Per null and subset: scored streamlines, median endpoint error and median surrogate error (deg)."""
    tract = Tract(subject, *ends)
    out = dict(n_pairs=len(ends[0]), n_valid=len(tract.a), cells={})
    if not len(tract.a):
        return out
    verts = subject.anat["verts"]
    distance = np.linalg.norm(verts[tract.a] - verts[tract.b], axis=1)
    out["length_valid"] = float(np.median(tract.length))
    for count, tag in ((subject.cfg.n_null, ""), (FEWER, f"_k{FEWER}")):
        nulls = surrogate_errors(subject, tract, cfg=type(subject.cfg)({**subject.cfg, "n_null": count}))
        full = {name: np.isfinite(null).all(1) for name, null in nulls.items()}
        for name, null in nulls.items():
            subsets = {"all": full[name]}
            if not tag:
                subsets["both"] = full["straight"] & full["geodesic"]
                subsets |= {pair: full[name] & (tract.pair == code) for code, pair in metrics.PAIRS.items()}
                subsets |= {f"{a}-{b}": full[name] & (distance >= a) & (distance < b) for a, b in BINS}
            for subset, chosen in subsets.items():
                medians = [float(np.median(x[chosen])) if chosen.any() else None for x in (tract.error, null)]
                out["cells"][f"{name}{tag}|{subset}"] = [int(chosen.sum()), *medians]
    return out


def run(sid):
    path = STORE / f"{sid}.json"
    if not path.exists():
        subject = Subject(sid)
        kinds = (*TRACKED, "near_straight", "near_surface")
        save_json([dict(sid=sid, control=kind) | score(subject, control(kind, subject)) for kind in kinds], path)


def method_scores(metric):
    """Scores of the reference, CSD and the networks on P3, seeds averaged."""
    reference, classical = read_scores(RUNS[12], "h1_reference.csv"), read_scores(RUNS[12], "protocols.csv")
    out = {
        "reference": reference[reference.method == "msmt_csd"].set_index("sid")[metric],
        "CSD P3": classical[(classical.method == "csd") & (classical.protocol == "P3")].set_index("sid")[metric],
    }
    for n_train, run_folder, variants in (
        (12, RUNS[12], ("path", "voxel")),
        (100, RUNS[100], ("path", "voxel")),
        (100, FODNET_RUN, ("fodnet",)),
    ):
        learned = read_scores(run_folder, "learned.csv").query("protocol == 'P3'")
        for variant in variants:
            scores = learned[learned.variant == variant].groupby("sid")[metric].agg(seed_mean)
            out[f"{variant} {n_train} P3"] = scores
    return out


def group_row(part, control, null, subset, item, first, second=None):
    values = first.dropna()
    if second is not None:
        values = pd.concat([first, second], axis=1, join="inner").dropna()
        values, second = values.iloc[:, 0], values.iloc[:, 1].to_numpy(float)
    values = values.to_numpy(float)
    q1, q3 = np.percentile(values, [25, 75]) if len(values) else (np.nan, np.nan)
    labels = dict(part=part, control=control, null=null, subset=subset, item=item, q1=q1, q3=q3)
    return labels | stats.paired_test(values, second, n_boot=N_BOOT)


def group_rows():
    records = [record for path in sorted(STORE.glob("[0-9]*.json")) for record in json.loads(path.read_text())]
    cells = [
        dict(control=r["control"], cell=cell, sid=int(r["sid"]), n_valid=r["n_valid"], n=n, error=error, null=null)
        for r in records
        for cell, (n, error, null) in r["cells"].items()
    ]
    cells = pd.DataFrame(cells).set_index(["control", "cell", "sid"])
    cells["share"] = cells.n / cells.n_valid
    cells["rsi"] = (1 - cells.error / cells.null).where(cells.n >= MINIMUM)
    rsi, label = cells.rsi.unstack("sid"), {"straight": "straight-line", "geodesic": "geodesic"}
    methods = {name: method_scores(NULLS[label[name]]) for name in label}
    for name in dict.fromkeys(r["control"] for r in records):
        for cell, one in cells.loc[name].groupby("cell", sort=False):
            one = one.droplevel("cell")
            null, subset = cell.split("|")
            null, few = label[null.split("_")[0]], "_k5" if null.endswith("_k5") else ""
            yield group_row("RSI", name, null, subset + few, "RSI", one.rsi)
            if subset == "all":
                yield group_row("scored share", name, null, subset + few, "scored / valid streamlines", one.share)
        for null, scores in methods.items() if name in ("random", "smooth", "noprior") else ():
            for method, values in scores.items():
                control_rsi = rsi.loc[(name, f"{null}|all")]
                yield group_row("method minus control", name, label[null], "all", method, values, control_rsi)
        length = pd.Series({int(r["sid"]): r.get("length_valid") for r in records if r["control"] == name}, dtype=float)
        yield group_row("valid streamlines", name, "", "all", "streamline length (mm)", length)
    for null, scores in methods.items():
        for method, values in scores.items():
            yield group_row("RSI of the methods", "", label[null], "all", method, values)


if __name__ == "__main__":
    steps = {
        "run": partial(run_all, run, subject_list()),
        "stats": lambda: write_results(pd.DataFrame(group_rows()), "uninformative_tracking.csv"),
    }
    steps[sys.argv[1]]()
