"""Scores of the tractograms of the separate run with the three nulls.

Output: outputs/separate_run/scores/ and scores.csv.gz, one row per subject, protocol, method and threshold.
Run: python analyses/score_strong_csd.py
"""

import json

import numpy as np

from common import SEPARATE, Subject, Tract
from common import (
    load_ends,
    read_folder,
    rsi_scores,
    run_all,
    save_rows,
    streamline_ends,
    subject_list,
    surrogate_errors,
)
from retinopath import metrics

JOINT = 5  # surrogates per streamline of the joint null


def joint_null(subject, tract, rng=None):
    """Errors of JOINT surrogates that match both the straight-line and the surface distance; NaN if there are fewer."""
    anat, key, cfg, rng = subject.anat, tract.key, subject.cfg, rng or np.random.default_rng(subject.cfg.seed)
    out = np.full((len(tract.a), JOINT), np.nan, np.float32)
    group = anat["hemi"][tract.b].astype(int) * 10 + anat["area"][tract.b]
    tolerance = lambda distance: np.maximum(cfg.prf.null_tol * distance, cfg.prf.null_tol_min_mm)[:, None]
    for code in np.unique(group):
        candidates = np.flatnonzero(key["valid"] & (anat["hemi"] == code // 10) & (anat["area"] == code % 10))
        if len(candidates) < JOINT:
            continue
        position = np.full(len(anat["verts"]), -1)
        position[candidates] = np.arange(len(candidates))
        members = np.flatnonzero(group == code)
        for start in range(0, len(members), 2000):
            rows = members[start : start + 2000]
            vertices, place = np.unique(tract.a[rows], return_inverse=True)
            near = np.ones((len(rows), len(candidates)), bool)
            straight = np.linalg.norm(anat["verts"][vertices][:, None] - anat["verts"][candidates][None], axis=2)
            for table in (straight, subject.graph.table(vertices, candidates)):
                distance = table[place]
                observed = distance[np.arange(len(rows)), position[tract.b[rows]]]
                near &= np.abs(distance - observed[:, None]) <= tolerance(observed)
            order = np.where(near, rng.random(near.shape), np.inf)
            picked = candidates[np.argpartition(order, JOINT - 1, axis=1)[:, :JOINT]]
            error = metrics.endpoint_error(key, np.repeat(tract.a[rows][:, None], JOINT, 1), picked)[0]
            enough = near.sum(1) >= JOINT
            out[rows[enough]] = error[enough]
    return out


def score(sid):
    path = SEPARATE / f"scores/{sid}.csv"
    if path.exists():
        return
    subject, rows, ends, accuracy = Subject(sid), [], {}, {}
    for run in ("main", "noise"):
        stored = load_ends(run, sid)
        ends |= {name: stored[name] for name in stored if "|" in name}
        accuracy |= json.loads(str(stored["accuracy"]))
    for job in sorted({name.rsplit("|", 1)[0] for name in ends}):
        protocol, method, threshold = job.split("|")
        tract = Tract(subject, *streamline_ends(ends, job))
        nulls = surrogate_errors(subject, tract)
        nulls["joint"] = joint_null(subject, tract)
        rsi = rsi_scores(tract, nulls)
        row = dict(sid=sid, protocol=protocol, method=method, threshold=float(threshold))
        row |= dict(n_tracked=int(ends[f"{job}|count"][1]), n_v1v3=len(ends[f"{job}|a"]), n_scored=len(tract.a))
        row |= {f"{name}_share": float(np.isfinite(null).all(1).mean()) for name, null in nulls.items()}
        row["length_mm"] = float(np.median(tract.length))
        row["acc"] = accuracy.get(f"{protocol}|{method}", [np.nan])[0]
        row |= {f"rsi_{name}": rsi[f"{name}_all"] for name in nulls}
        for code, pair in metrics.PAIRS.items():
            row |= {f"n_{pair}": int((tract.pair == code).sum())} | {f"{n}_{pair}": rsi[f"{n}_{pair}"] for n in nulls}
        rows.append(row)
    save_rows(rows, path, sid)


if __name__ == "__main__":
    run_all(score, sorted(subject_list()))
    table = read_folder(SEPARATE / "scores")
    table.to_csv(SEPARATE / "scores.csv.gz", index=False, float_format="%.5f")
