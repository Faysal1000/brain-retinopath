"""The joint null on tractograms without directional information, compared with the methods on P1 to P3 and D12.

Input: the prepared scans and the scores of the separate run. Output: outputs/separate_run/controls/ and joint_null_controls.csv.
Run: python analyses/joint_null_controls.py
"""

import numpy as np
import pandas as pd

from common import CORE, N_BOOT, SEPARATE, Subject, Tract
from common import read_folder, run_all, save_rows, seed_mean, subject_list, without_seed, write_results
from retinopath import metrics, stats
from score_strong_csd import joint_null
from uninformative_tracking import control

KINDS, STORE = ("random", "smooth", "noprior", "near_straight", "near_surface"), SEPARATE / "controls"


def run(sid):
    path, rows = STORE / f"{sid}.csv", []
    if path.exists():
        return
    subject = Subject(sid)
    for kind in KINDS:
        tract = Tract(subject, *control(kind, subject, realizations=2))
        null = joint_null(subject, tract)
        share = float(np.isfinite(null).all(1).mean()) if len(tract.a) else np.nan
        row = dict(sid=sid, control=kind, n_scored=len(tract.a), share=share)
        rows.append(row | dict(rsi=metrics.rsi(tract.error, null)))
    save_rows(rows, path, sid)


def group_rows():
    table = read_folder(STORE)
    rsi, share = (table.pivot(index="sid", columns="control", values=name) for name in ("rsi", "share"))
    for kind in KINDS:
        quartiles = dict(q1=rsi[kind].quantile(0.25), q3=rsi[kind].quantile(0.75), scored_share=share[kind].median())
        yield dict(part="level", first=kind) | stats.paired_test(rsi[kind], n_boot=N_BOOT) | quartiles
    scores = pd.read_csv(SEPARATE / "scores.csv.gz").query("threshold == 0.7")
    scores = scores[scores.protocol.isin(["REF", *CORE, "D12"])].assign(variant=without_seed(scores.method))
    for (protocol, method), values in (
        scores.groupby(["protocol", "variant", "sid"]).rsi_joint.agg(seed_mean).groupby(level=[0, 1])
    ):
        values = values.droplevel([0, 1])
        for kind in KINDS:
            row = dict(part="method - control", protocol=protocol, first=method, second=kind)
            yield row | stats.paired_test(values, rsi[kind].reindex(values.index), n_boot=2_000)


if __name__ == "__main__":
    run_all(run, sorted(subject_list()))
    write_results(pd.DataFrame(group_rows()), "joint_null_controls.csv")
