"""Further checks of the RSI results (Supplementary Table S13), from the per-subject result files.

No new training, inference or tracking. Inputs are the result files of the 12-subject run (run/results: protocols.csv,
learned.csv, degradation.csv, sampling.csv, h1_reference.csv) and of the 100-subject run kept with FOD-Net
(fodnet_train100/results/learned.csv, outputs_train100/results/protocols.csv).

1. H4a on the sweep protocols only (12-subject run). The H4a test of notebook 09 (per subject, Spearman correlation
   across protocols between the other-subject severity and the gain of FODRefine over CSD, > 0 over subjects, and
   > the same correlation of the retrack control) repeated on the nine one-factor sweeps and on the eight sweeps never
   used in training (D32 left out). One-sided Wilcoxon, bootstrap CI of the median.
2. Sampling threshold 0.1 vs 0.7 (12-subject run, P1-P3): median paired RSI differences FODRefine-path - FODRefine-voxel,
   FODRefine-path - CSD and FODRefine-voxel - CSD at both thresholds (two-sided Wilcoxon), to see whether the
   ordering of the three methods changes with the threshold.
3. Vertex coverage (P3): per subject, the mean over the six area-pair coverages (fraction of valid pRF vertices of an
   area reached by at least one end of a V1-V2, V2-V3 or V1-V3 streamline), for CSD, FODRefine-path, FODRefine-voxel
   (seeds averaged) and, at 100 training subjects, FOD-Net; paired differences against CSD (two-sided Wilcoxon); the
   reference tractography (MSMT-CSD, full scan) for comparison.
4. Geodesic null: the same contrasts with rsi_ree_geodesic_all (surrogates matched by distance along the white surface
   instead of straight-line distance): FODRefine-path / -voxel minus CSD on P1-P3 at 12, 35 and 100 training subjects,
   FOD-Net minus CSD at 100, and on all 12 protocols of the 12-subject run FODRefine-path minus CSD, the CSD loss (reference
   minus CSD) and the retrack control minus CSD.
Output: analyses/review_checks.csv. Run: python review_checks.py (project .venv)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RESULTS_ROOT", os.path.dirname(HERE))  # folder with run/, outputs_train100/, fodnet_train100/
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from retinopath import stats as S  # noqa: E402

B = 10_000
R12 = os.path.join(ROOT, "run", "results")
R100 = os.path.join(ROOT, "outputs_train100", "results")
F100 = os.path.join(ROOT, "fodnet_train100", "results")
OUT = os.environ.get("ANALYSES_OUT", HERE)
CLINICAL = ["P1", "P2", "P3"]
SWEEPS = ["D64", "D32", "D12", "V20", "V25", "N30", "N15", "N10", "N7"]
COVERAGE = ["coverage_V1-V2_V1", "coverage_V1-V2_V2", "coverage_V2-V3_V2", "coverage_V2-V3_V3",
            "coverage_V1-V3_V1", "coverage_V1-V3_V3"]
all_seeds = lambda values: values.mean(skipna=False)  # noqa: E731
variant_of = lambda method: method.str.extract(r"net_(.*)_s\d+")[0].fillna(method)  # noqa: E731
rows = []


def add(analysis, protocol, contrast, test):
    rows.append(dict(analysis=analysis, protocol=protocol, contrast=contrast, **test))


# 1. H4a on subsets of protocols (same construction as notebook 09, cell 5)
classical = pd.read_csv(os.path.join(R12, "protocols.csv"))
learned = pd.read_csv(os.path.join(R12, "learned.csv"))
reference = pd.read_csv(os.path.join(R12, "h1_reference.csv"))
ref_rsi = reference[reference.method == "msmt_csd"].set_index("sid")["rsi_ree_all"]
pool = pd.concat([classical[classical.protocol.isin(CLINICAL) & (classical.method == "csd")],
                  learned[learned.protocol.isin(CLINICAL)], pd.read_csv(os.path.join(R12, "degradation.csv"))])
pool["variant"] = variant_of(pool.method)
pool = pool[pool.variant.isin(["csd", "csd+retrack", "path", "voxel"])].groupby(
    ["sid", "protocol", "variant"]).rsi_ree_all.agg(all_seeds).unstack("variant")
pool["own_severity"] = pool.index.get_level_values("sid").map(ref_rsi).to_numpy() - pool.csd
by_protocol = {p: col.droplevel("protocol") for p, col in pool.own_severity.groupby(level="protocol")}
pool["severity"] = [by_protocol[p].drop(sid).median() for sid, p in pool.index]
pool["gain_control"] = pool["csd+retrack"] - pool.csd
for variant in ("path", "voxel"):
    pool[f"gain_{variant}"] = pool[variant] - pool.csd


def correlation(frame, gain):
    return pd.Series({sid: spearmanr(f["severity"], f[gain])[0] if len(f) >= 4 else np.nan
                      for sid, f in frame[["severity", gain]].dropna().groupby(level="sid")}, dtype=float)


subsets = {"9 sweeps": SWEEPS, "8 sweeps not in training": [p for p in SWEEPS if p != "D32"]}
for name, protocols in subsets.items():
    frame = pool[pool.index.get_level_values("protocol").isin(protocols)]
    control = correlation(frame, "gain_control")
    for variant in ("path", "voxel"):
        rho = correlation(frame, f"gain_{variant}")
        add(f"H4a, {name}", "-", f"severity-gain rho > 0, {variant}", S.paired_test(rho, alternative="greater", n_boot=B))
        add(f"H4a, {name}", "-", f"rho of {variant} > rho of retrack control",
            S.paired_test(rho, control.reindex(rho.index), "greater", n_boot=B))
    add(f"H4a, {name}", "-", "severity-gain rho, retrack control (descriptive)", S.paired_test(control, n_boot=B))

# 2. Sampling threshold 0.1 (sampling.csv) against 0.7 (protocols.csv / learned.csv)
low = pd.read_csv(os.path.join(R12, "sampling.csv"))
low["variant"] = variant_of(low.method)
high = pd.concat([classical[classical.protocol.isin(CLINICAL) & (classical.method == "csd")], learned[learned.protocol.isin(CLINICAL)]])
high["variant"] = variant_of(high.method)
for threshold, frame in (("0.1", low), ("0.7", high)):
    wide = frame[frame.variant.isin(["csd", "path", "voxel"])].groupby(["sid", "protocol", "variant"]).rsi_ree_all.agg(all_seeds).unstack("variant")
    for protocol in CLINICAL:
        w = wide.xs(protocol, level="protocol")
        for a, b in (("path", "voxel"), ("path", "csd"), ("voxel", "csd")):
            add(f"sampling threshold {threshold}", protocol, f"RSI {a} - {b}", S.paired_test(w[a], w[b], n_boot=B))

# 3. Vertex coverage on P3
def coverage_table(classical_csv, learned_csv, variants):
    cl = pd.read_csv(classical_csv)
    le = pd.read_csv(learned_csv)
    le["variant"] = variant_of(le.method)
    cl = cl[(cl.protocol == "P3") & (cl.method == "csd")].assign(variant="csd")
    le = le[(le.protocol == "P3") & le.variant.isin(variants)]
    both = pd.concat([cl, le])
    both["coverage"] = both[COVERAGE].mean(axis=1, skipna=False)
    return both.groupby(["sid", "variant"]).coverage.agg(all_seeds).unstack("variant")


for label, table, variants in (
        ("12 training subjects", coverage_table(os.path.join(R12, "protocols.csv"), os.path.join(R12, "learned.csv"), ["path", "voxel"]), ["path", "voxel"]),
        ("100 training subjects", coverage_table(os.path.join(R100, "protocols.csv"), os.path.join(F100, "learned.csv"), ["path", "voxel", "fodnet"]), ["path", "voxel", "fodnet"])):
    if label.startswith("12"):
        ref = reference[reference.method == "msmt_csd"].set_index("sid")[COVERAGE].mean(axis=1, skipna=False)
        add(f"vertex coverage, {label}", "REF", "median coverage, reference", S.paired_test(ref, n_boot=B))
    add(f"vertex coverage, {label}", "P3", "median coverage, csd", S.paired_test(table["csd"], n_boot=B))
    for variant in variants:
        add(f"vertex coverage, {label}", "P3", f"median coverage, {variant}", S.paired_test(table[variant], n_boot=B))
        add(f"vertex coverage, {label}", "P3", f"coverage {variant} - csd", S.paired_test(table[variant], table["csd"], n_boot=B))

# 4. Geodesic null
R35 = os.path.join(ROOT, "outputs_train35", "results")
G = "rsi_ree_geodesic_all"


def net_vs_csd(classical_csv, learned_csv, variants, metric, protocols):
    cl = pd.read_csv(classical_csv)
    le = pd.read_csv(learned_csv)
    le["variant"] = variant_of(le.method)
    for protocol in protocols:
        csd = cl[(cl.protocol == protocol) & (cl.method == "csd")].set_index("sid")[metric]
        for variant in variants:
            x = le[(le.protocol == protocol) & (le.variant == variant)].groupby("sid")[metric].agg(all_seeds)
            if len(x):
                yield protocol, variant, S.paired_test(x, csd.reindex(x.index), n_boot=B)


for label, cl, le, variants in (("12 training subjects", os.path.join(R12, "protocols.csv"), os.path.join(R12, "learned.csv"), ["path", "voxel"]),
                                ("35 training subjects", os.path.join(R35, "protocols.csv"), os.path.join(R35, "learned.csv"), ["path", "voxel"]),
                                ("100 training subjects", os.path.join(R100, "protocols.csv"), os.path.join(F100, "learned.csv"), ["path", "voxel", "fodnet"])):
    for protocol, variant, test in net_vs_csd(cl, le, variants, G, CLINICAL):
        add(f"geodesic null, {label}", protocol, f"RSI {variant} - csd", test)
deg = pd.concat([classical[classical.method == "csd"], learned, pd.read_csv(os.path.join(R12, "degradation.csv"))])
deg["variant"] = variant_of(deg.method)
gwide = deg[deg.variant.isin(["csd", "csd+retrack", "path", "voxel"])].groupby(["sid", "protocol", "variant"])[G].agg(all_seeds).unstack("variant")
ref_geo = reference[reference.method == "msmt_csd"].set_index("sid")[G]
for protocol in CLINICAL + SWEEPS:
    w = gwide.xs(protocol, level="protocol")
    add("geodesic null, retrack control", protocol, "RSI csd+retrack - csd", S.paired_test(w["csd+retrack"], w["csd"], n_boot=B))
    add("geodesic null, loss of CSD", protocol, "RSI loss reference - csd", S.paired_test(ref_geo.reindex(w.index), w["csd"], n_boot=B))
    if protocol not in CLINICAL:
        add("geodesic null, 12 training subjects", protocol, "RSI path - csd", S.paired_test(w["path"], w["csd"], n_boot=B))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "review_checks.csv"), index=False)
with pd.option_context("display.width", 200, "display.max_rows", 200):
    print(out[["analysis", "protocol", "contrast", "n", "median", "ci_lo", "ci_hi", "p"]].round(4).to_string(index=False))
