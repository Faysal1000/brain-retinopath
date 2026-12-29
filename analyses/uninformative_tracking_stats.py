"""Statistics of uninformative_tracking.py (Supplementary Tables S17a and S17b, Fig. S7): what the two nulls of the RSI give to
tractograms without directional information, and how far the methods of the paper lie above them.

Reads the per-subject results in TRACKING_OUT and the per-subject scores of the paper in RESULTS_ROOT. Writes uninformative_tracking.csv
(group statistics only) to ANALYSES_OUT. Subset names: all = every streamline the null can score; both = streamlines that both nulls can
score; V1-V2 ... = area pairs; 0-5 ... = straight-line distance between the two ends (mm). _k5 = five surrogates per streamline
instead of 20. Tests: Wilcoxon signed-rank; intervals: 95% bootstrap interval of the median.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RESULTS_ROOT", os.path.dirname(HERE))  # folder with run/, outputs_train100/, fodnet_train100/
sys.path.insert(0, os.path.join(os.environ.get("RETINO_REPO", os.path.dirname(HERE)), "src"))
from retinopath import stats as S  # noqa: E402

FOLDER = os.environ.get("TRACKING_OUT", os.path.join(HERE, "uninformative_tracking"))
OUT = os.environ.get("ANALYSES_OUT", HERE)
B, MINIMUM = 10_000, 20  # bootstrap resamples; streamlines needed for an RSI
METRIC = {"straight": "rsi_ree_all", "geodesic": "rsi_ree_geodesic_all"}
NULL = {"straight": "straight-line", "geodesic": "geodesic"}

records = [r for f in sorted(glob.glob(os.path.join(FOLDER, "[0-9]*.json"))) for r in json.load(open(f))]
table = pd.DataFrame([dict(sid=int(r["sid"]), control=r["control"], cell=cell, n=v[0], share=v[0] / r["n_valid"] if r["n_valid"] else np.nan,
                           rsi=1 - v[1] / v[2] if v[0] >= MINIMUM else np.nan) for r in records for cell, v in r["cells"].items()])
info = pd.DataFrame([{k: v for k, v in r.items() if k != "cells"} for r in records]).astype({"sid": int}).set_index("sid")
controls = list(dict.fromkeys(info.control))
rsi = table.pivot(index="sid", columns=["control", "cell"], values="rsi")
rows = []


def add(part, control, null, subset, item, x, y=None):
    pair = pd.concat([x, y], axis=1, join="inner").dropna() if y is not None else x.dropna().to_frame()
    first = pair.iloc[:, 0].to_numpy(float)
    result = S.paired_test(first, pair.iloc[:, 1].to_numpy(float) if y is not None else None, n_boot=B)
    q1, q3 = np.percentile(first, [25, 75]) if len(first) else (np.nan, np.nan)
    rows.append(dict(part=part, control=control, null=null, subset=subset, item=item, q1=q1, q3=q3, **result))


def paper(metric):
    """Per-subject scores of the paper; networks are averaged over their training seeds."""
    read = lambda *p: pd.read_csv(os.path.join(ROOT, *p))  # noqa: E731
    reference, classical = read("run", "results", "h1_reference.csv"), read("run", "results", "protocols.csv")
    out = {"reference": reference[reference.method == "msmt_csd"].set_index("sid")[metric],
           "CSD P3": classical[(classical.method == "csd") & (classical.protocol == "P3")].set_index("sid")[metric]}
    for folder, variants, n in (("run", ("path", "voxel"), 12), ("outputs_train100", ("path", "voxel"), 100), ("fodnet_train100", ("fodnet",), 100)):
        learned = read(folder, "results", "learned.csv")
        for variant in variants:
            chosen = learned[(learned.protocol == "P3") & learned.method.str.match(rf"net_{variant}_s\d+$")]
            out[f"{variant} {n} P3"] = chosen.groupby("sid")[metric].agg(lambda v: v.mean(skipna=False))
    return out


for control in controls:
    these = info[info.control == control]
    for cell in dict.fromkeys(table[table.control == control].cell):
        name, subset = cell.split("|")
        null, few = NULL[name.split("_")[0]], "_k5" if name.endswith("_k5") else ""
        add("RSI", control, null, subset + few, "RSI", rsi[control, cell])
        if subset == "all":
            add("scored share", control, null, subset + few, "scored / valid streamlines",
                table[(table.control == control) & (table.cell == cell)].set_index("sid").share)
    for null in METRIC if control in ("random", "smooth", "noprior") else ():  # the controls without directional information
        for method, values in paper(METRIC[null]).items():
            add("method minus control", control, NULL[null], "all", method, values, rsi[control, f"{null}|all"])
    add("valid streamlines", control, "", "all", "streamline length (mm)", these.length_valid.astype(float))

for null, metric in METRIC.items():
    for method, values in paper(metric).items():
        add("RSI of the methods", "", NULL[null], "all", method, values)

result = pd.DataFrame(rows)
result.to_csv(os.path.join(OUT, "uninformative_tracking.csv"), index=False)
print(f"{info.index.nunique()} subjects, {len(result)} rows")
