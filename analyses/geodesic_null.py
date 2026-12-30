"""The hypothesis tests with both nulls (Table 3, Supplementary Table S2), the area pairs (S8c) and the alternative keys (S10).

Every RSI-based hypothesis test of notebook 09 is repeated with rsi_ree_geodesic_all (surrogates matched by distance along the white
surface) next to rsi_ree_all (straight-line distance), at 12, 35 and 100 training subjects, from the per-subject result files. The
straight-line rows reproduce confirmatory_tests.csv, csd_comparison_tests.csv and degradation_tests.csv (checked at the end).

1. H2, H3, the RSI tests of the directional comparison with CSD, H4a, the H4a control and H4b, under both nulls.
2. Area pairs: RSI difference to CSD on P1-P3 and D12 (V20 and V25: the reference alone), under both nulls, pooled over the pairs, at a fixed mix of pairs (mean of the
   within-pair differences weighted by CSD's share of each pair among its streamlines with valid pRF ends) and within each pair, for
   the reference, FODRefine-path (12, 35, 100 training subjects), FODRefine-voxel and FOD-Net (100). Holm correction over the 18
   within-pair tests on P3 with 100 training subjects (three networks, three pairs, two nulls).
3. FODRefine-path against CSD on P3 with the group-average and atlas keys (straight-line null).
Output: analyses/geodesic_null.csv. Run: python geodesic_null.py (project .venv)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RESULTS_ROOT", os.path.dirname(HERE))  # folder with run/, outputs_train35/, outputs_train100/, fodnet_train100/
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from retinopath import stats as S  # noqa: E402

B = 10_000
OUT = os.environ.get("ANALYSES_OUT", HERE)
RES = {12: os.path.join(ROOT, "run", "results"), 35: os.path.join(ROOT, "outputs_train35", "results"),
       100: os.path.join(ROOT, "outputs_train100", "results")}
F100 = os.path.join(ROOT, "fodnet_train100", "results")
NULLS = {"straight-line": "rsi_ree_all", "geodesic": "rsi_ree_geodesic_all"}
CLINICAL, PAIRS = ["P1", "P2", "P3"], ["V1-V2", "V2-V3", "V1-V3"]
SWEEPS = ["D64", "D32", "D12", "V20", "V25", "N30", "N15", "N10", "N7"]
RSI_MARGIN = 0.05
all_seeds = lambda values: values.mean(skipna=False)  # noqa: E731
variant_of = lambda method: method.str.extract(r"net_(.*)_s\d+")[0].fillna(method)  # noqa: E731
rows = []


def add(part, null, n_train, protocol, test, result):
    rows.append(dict(part=part, null=null, n_train=n_train, protocol=protocol, test=test, **result))


def read(folder, name):
    frame = pd.read_csv(os.path.join(folder, name))
    frame["variant"] = variant_of(frame.method)
    frame["ree_scored_all"] = (1 - frame.rsi_ree_all) * frame.ree_null_median_all
    return frame


for n_train, folder in RES.items():
    classical, learned, sweeps = read(folder, "protocols.csv"), read(folder, "learned.csv"), read(folder, "degradation.csv")
    reference = pd.read_csv(os.path.join(RES[12], "h1_reference.csv"))
    reference = reference[reference.method == "msmt_csd"].set_index("sid")
    csd = classical[(classical.method == "csd") & classical.protocol.isin(CLINICAL)]
    nets = learned[learned.variant.isin(["path", "voxel"]) & learned.protocol.isin(CLINICAL)]
    for null, metric in NULLS.items():
        wide = pd.concat([csd, nets]).groupby(["sid", "protocol", "variant"])[metric].agg(all_seeds).unstack("variant")
        ref = reference[metric]
        # H2 (same construction as notebook 09, cell 2)
        acc = pd.concat([csd, nets]).groupby(["sid", "protocol", "variant"]).acc.agg(all_seeds).unstack("variant")
        lost = wide.index.get_level_values("sid").map(ref).to_numpy() - wide.csd
        cells = pd.DataFrame({"acc": (acc.voxel - acc.csd) / (1 - acc.csd), "rsi": ((wide.voxel - wide.csd) / lost).where(lost >= 0.02)})
        cells = cells.replace([np.inf, -np.inf], np.nan).dropna().groupby(level="sid").median()
        add("hypothesis tests", null, n_train, "P1-P3", "H2: recovery of ACC > recovery of RSI, voxel", S.paired_test(cells.acc, cells.rsi, "greater", n_boot=B))
        for protocol in CLINICAL:
            w = wide.xs(protocol, level="protocol")
            add("hypothesis tests", null, n_train, protocol, "H3: RSI path > voxel", S.paired_test(w.path, w.voxel, "greater", n_boot=B))
            add("hypothesis tests", null, n_train, protocol, "CSD comparison: RSI voxel < csd", S.paired_test(w.voxel, w.csd, "less", n_boot=B))
        # H4 (same construction as notebook 09, cell 5)
        pool = pd.concat([csd, nets, sweeps])
        pool = pool[pool.variant.isin(["csd", "csd+retrack", "path", "voxel"])].groupby(["sid", "protocol", "variant"])[metric].agg(all_seeds).unstack("variant")
        own = pool.index.get_level_values("sid").map(ref).to_numpy() - pool.csd
        by_protocol = {p: column.droplevel("protocol") for p, column in own.groupby(level="protocol")}
        pool["severity"] = [by_protocol[p].drop(sid).median() for sid, p in pool.index]
        rho = {}
        for variant in ("path", "voxel", "csd+retrack"):
            frame = pd.DataFrame({"severity": pool.severity, "gain": pool[variant] - pool.csd}).dropna()
            rho[variant] = pd.Series({sid: spearmanr(f.severity, f.gain)[0] if len(f) >= 4 else np.nan for sid, f in frame.groupby(level="sid")}, dtype=float)
        family = []
        for variant in ("path", "voxel"):
            family.append(("all 12", f"H4a: severity-gain rho > 0, {variant}", S.paired_test(rho[variant], alternative="greater", n_boot=B)))
            family.append(("all 12", f"H4a control: rho of {variant} > rho of retrack control",
                           S.paired_test(rho[variant], rho["csd+retrack"].reindex(rho[variant].index), "greater", n_boot=B)))
        for protocol in CLINICAL + SWEEPS:
            w = pool.xs(protocol, level="protocol")
            family.append((protocol, "H4b: RSI path not worse than csd (margin 0.05)", S.paired_test(w.path, w.csd, "greater", shift=RSI_MARGIN, n_boot=B)))
        for (protocol, test, result), p_holm in zip(family, S.correct([r["p"] for _, _, r in family], "holm")):
            add("hypothesis tests", null, n_train, protocol, test, dict(result, p_holm=p_holm))
# 3. alternative keys
for n_train in (12, 100):
    pooled = pd.concat([read(RES[n_train], "protocols.csv"), read(RES[n_train], "learned.csv")])
    pooled = pooled[(pooled.protocol == "P3") & pooled.variant.isin(["csd", "path"])]
    for label, column in (("RSI, group-average key", "template_rsi_ree_all"), ("RSI, atlas key", "atlas_rsi_ree_all")):
        w = pooled.groupby(["sid", "variant"])[column].agg(all_seeds).unstack("variant")
        add("parts and keys", "straight-line", n_train, "P3", f"{label}: path - csd", S.paired_test(w.path, w.csd, n_boot=B))

# 2. area pairs
COUNTS, STEM = [f"n_{pair}" for pair in PAIRS], {"straight-line": "rsi_ree_", "geodesic": "rsi_ree_geodesic_"}


def by_pair(name, n_train, protocol, scores, base):
    """RSI difference of a method to CSD (both indexed by subject): pooled, at CSD's mix of pairs and within each pair."""
    counts = base[COUNTS].set_axis(PAIRS, axis=1)
    mix = counts.div(counts.sum(axis=1), axis=0)
    for null, stem in STEM.items():
        within = pd.concat({pair: scores[stem + pair] - base[stem + pair] for pair in PAIRS}, axis=1)
        contrasts = {"pooled": scores[stem + "all"] - base[stem + "all"], "fixed mix": (within * mix).sum(axis=1, skipna=False), **within}
        for item, difference in contrasts.items():
            add("area pairs", null, n_train, protocol, f"{name} - csd, {item}", S.paired_test(difference, n_boot=B))
    add("area pairs", "", n_train, protocol, f"V1-V2 share, {name}", S.paired_test(scores.v1v2_share, n_boot=B))


def with_share(frame):
    return frame.assign(v1v2_share=frame["n_V1-V2"] / frame[COUNTS].sum(axis=1))


reference = with_share(pd.read_csv(os.path.join(RES[12], "h1_reference.csv")).query("method == 'msmt_csd'")).set_index("sid")
for protocol in CLINICAL + ["D12", "V20", "V25"]:
    source = pd.concat([read(RES[12], "protocols.csv"), read(RES[12], "degradation.csv")])
    base = with_share(source[(source.method == "csd") & (source.protocol == protocol)].drop_duplicates("sid")).set_index("sid")
    add("area pairs", "", "", protocol, "V1-V2 share, csd", S.paired_test(base.v1v2_share, n_boot=B))
    by_pair("reference", "", protocol, reference.reindex(base.index), base)
    if protocol in ("V20", "V25"):  # the reference alone
        continue
    for n_train, folder, variants in ((12, RES[12], ("path",)), (35, RES[35], ("path",)), (100, RES[100], ("path", "voxel")), (100, F100, ("fodnet",))):
        if folder == F100 and protocol not in CLINICAL:
            continue  # FOD-Net is scored on P1-P3
        learned = read(folder, "learned.csv" if protocol in CLINICAL else "degradation.csv")
        for variant in variants:
            chosen = with_share(learned[(learned.variant == variant) & (learned.protocol == protocol)])
            scores = chosen.groupby("sid")[["v1v2_share"] + [stem + item for stem in STEM.values() for item in ("all", *PAIRS)]].agg(all_seeds)
            by_pair(variant, n_train, protocol, scores.reindex(base.index), base)

out = pd.DataFrame(rows)
family = out.index[(out.part == "area pairs") & (out.protocol == "P3") & (out.n_train == 100) & out.test.str.contains(r" - csd, V\d")]
assert len(family) == 18
out.loc[family, "p_holm"] = S.correct(out.loc[family, "p"], "holm")
# Holm correction within the families of notebook 09, with the RSI tests under the given null in place of the straight-line
# ones; the tests that do not use the RSI null (H1 on eccentricity and polar angle, ACC, path error) stay as published
names = {"confirmatory_tests.csv": {"recovery of ACC > recovery of RSI, voxel-only network": ("H2: recovery of ACC > recovery of RSI, voxel", "P1-P3"),
                                    **{f"RSI path > voxel-only, {p}": ("H3: RSI path > voxel", p) for p in CLINICAL}},
         "csd_comparison_tests.csv": {("RSI voxel-only < classical CSD", p): ("CSD comparison: RSI voxel < csd", p) for p in CLINICAL}
         | {("RSI path not worse than classical CSD", p): ("H4b: RSI path not worse than csd (margin 0.05)", p) for p in CLINICAL}}
out["p_holm_csd_family"] = np.nan
for n_train, folder in RES.items():
    for null in NULLS:
        for file, mapping in names.items():
            family = pd.read_csv(os.path.join(folder, file))
            place = {}
            for i, r in family.iterrows():
                key = r.test if r.test in mapping else (r.test, r.get("protocol"))
                if key in mapping:
                    test, protocol = mapping[key]
                    j = out.index[(out.part == "hypothesis tests") & (out.null == null) & (out.n_train == n_train) & (out.test == test) & (out.protocol == protocol)][0]
                    family.loc[i, "p"], place[i] = out.loc[j, "p"], j
            assert len(place) == len(mapping)
            holm = S.correct(family.p, "holm")
            for i, j in place.items():
                out.loc[j, "p_holm_csd_family" if out.loc[j, "test"].startswith("H4b") else "p_holm"] = holm[i]
out.to_csv(os.path.join(OUT, "geodesic_null.csv"), index=False)

# check: the straight-line rows equal the published tests (median and p)
def published(folder, name, test, protocol=None):
    t = pd.read_csv(os.path.join(folder, name))
    t = t[t.test == test] if protocol is None else t[(t.test == test) & (t.protocol == protocol)]
    return t.iloc[0]


worst = 0.0
for n_train, folder in RES.items():
    mine = out[(out.null == "straight-line") & (out.n_train == n_train) & (out.part == "hypothesis tests")]
    pick = lambda test, protocol: mine[(mine.test == test) & (mine.protocol == protocol)].iloc[0]
    pairs = [(pick("H2: recovery of ACC > recovery of RSI, voxel", "P1-P3"), published(folder, "confirmatory_tests.csv", "recovery of ACC > recovery of RSI, voxel-only network"))]
    pairs += [(pick("H3: RSI path > voxel", p), published(folder, "confirmatory_tests.csv", f"RSI path > voxel-only, {p}")) for p in CLINICAL]
    for v in ("path", "voxel"):
        pairs.append((pick(f"H4a: severity-gain rho > 0, {v}", "all 12"), published(folder, "degradation_tests.csv", f"severity-gain correlation > 0, {v}")))
        pairs.append((pick(f"H4a control: rho of {v} > rho of retrack control", "all 12"), published(folder, "degradation_tests.csv", f"severity-gain correlation of {v} > control")))
    pairs += [(pick("H4b: RSI path not worse than csd (margin 0.05)", p), published(folder, "degradation_tests.csv", "RSI path not worse than classical CSD", p)) for p in CLINICAL + SWEEPS]
    for a, b in pairs:
        worst = max(worst, abs(a["median"] - b["median"]), abs(a["p"] - b["p"]))
print(f"largest deviation of the straight-line rows from the published tests (median, p): {worst:.2e}")
