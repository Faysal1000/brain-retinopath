"""The joint null (surrogates matched in both distances) on the synthetic connections of known_connections.py.

Input: as known_connections.py. Output: joint_null_check.csv.
Run: python analyses/joint_null_check.py
"""

import numpy as np
import pandas as pd

from common import N_BOOT, Tract, run_all, scored_subjects, write_results
from known_connections import SyntheticSubject
from retinopath import metrics, stats
from score_strong_csd import joint_null

BASELINE = "change|baseline"
CHANGES = ["redrawn", "more ordered", "fewer ordered", "longer 40%", "longer 40%, straight", "longer 40%, surface"]
CHANGES = [f"change|{name}" for name in (*CHANGES, "chance: all straight", "chance: all surface", "pairs: CSD")]
SWITCHES = {"60%": ("change|chance: all surface", "change|chance: all straight")}
SWITCHES["40%"] = "swap|0.4 surface", "swap|0.4 straight"
CONDITIONS = ["calibration|0", "calibration|4", "calibration|random", BASELINE, *CHANGES, *SWITCHES["40%"][::-1]]


def run(sid):
    """{condition: (RSI, share of scored connections)}"""
    subject, out = SyntheticSubject(sid), {}
    for name, (a, b, pair, _) in subject.draw_all(CONDITIONS):
        tract = Tract(subject, a, b, pair)
        null = joint_null(subject, tract)
        out[name] = metrics.rsi(tract.error, null), np.isfinite(null).all(1).mean() if len(a) else np.nan
    return out


if __name__ == "__main__":
    data = run_all(run, scored_subjects())
    rsi, share = (pd.DataFrame([{name: x[i] for name, x in row.items()} for row in data]) for i in (0, 1))
    test = lambda first, second: stats.paired_test(rsi[first], rsi[second], n_boot=N_BOOT)
    rows = [dict(part="level", item=c, median=rsi[c].median(), scored_share=share[c].median()) for c in CONDITIONS]
    rows += [dict(part="change", item=name.split("|")[1]) | test(name, BASELINE) for name in CHANGES]
    rows += [dict(part=f"switch, {x}", item="surface - straight") | test(*pair) for x, pair in SWITCHES.items()]
    write_results(pd.DataFrame(rows), "joint_null_check.csv")
