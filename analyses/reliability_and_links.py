"""Reliability of the RSI, H1 against the proximity bound, and the link between voxel-wise and retinotopic gains (Supplementary
Table S16). From the stored per-subject result files; no new training, inference or tracking.

1. H1 against each subject's own proximity-only bound instead of 0 (paired one-sided Wilcoxon, Holm over the six tests), and the
   same for the pooled RSI with both nulls.
2. Test-retest reliability of the RSI for individual subjects: HCP retest (reference tractogram, 20 subjects) and the two NSD
   diffusion runs (CSD, 8 subjects). ICC(2,1) with a subject bootstrap interval, within-subject SD, 95% limits of agreement.
3. Across-subject Spearman correlation between the ACC gain and the RSI gain over CSD (P1-P3, both nulls, 12 and 100 training subjects).
4. Median streamline length and streamline counts per method (12 training subjects).
5. Signal U-Net and Voxel MLP against CSD in RSI and ACC with 100 training subjects (two-sided Wilcoxon).
Output: analyses/reliability_and_links.csv. Run: python reliability_and_links.py (project .venv)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RESULTS_ROOT", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from retinopath import stats as S  # noqa: E402

B = 10_000
OUT = os.environ.get("ANALYSES_OUT", HERE)
R12, R100 = os.path.join(ROOT, "run", "results"), os.path.join(ROOT, "outputs_train100", "results")
F100 = os.path.join(ROOT, "fodnet_train100", "results")
NULLS = {"straight-line": "rsi_ree_all", "geodesic": "rsi_ree_geodesic_all"}
all_seeds = lambda values: values.mean(skipna=False)  # noqa: E731
variant_of = lambda method: method.str.extract(r"net_(.*)_s\d+")[0].fillna(method)  # noqa: E731
rows = []


def read(folder, name):
    frame = pd.read_csv(os.path.join(folder, name))
    frame["variant"] = variant_of(frame.method)
    return frame


def add(part, item, null="", protocol="", n_train="", **values):
    rows.append(dict(part=part, item=item, null=null, protocol=protocol, n_train=n_train, **values))


# 1. H1 against the proximity-only bound
h1 = read(R12, "h1_reference.csv")
ref, bound = h1[h1.method == "msmt_csd"].set_index("sid"), h1[h1.method == "proximity"].set_index("sid")
tests = []
for pair in ("V1-V2", "V2-V3", "V1-V3"):
    for quantity, name in (("dlogecc", "eccentricity"), ("dang", "polar angle")):
        column = f"rsi_{quantity}_{pair}"
        tests.append((f"{name}, {pair}", bound[column].median(), S.paired_test(ref[column], bound[column].reindex(ref.index), "greater", n_boot=B)))
for (item, level, test), p_holm in zip(tests, S.correct([t["p"] for _, _, t in tests], "holm")):
    add("H1 against the proximity bound", item, bound_median=level, p_holm=p_holm, **test)
for null, column in NULLS.items():
    other = bound[column].reindex(ref.index)
    ok = ref[column].notna() & other.notna()
    add("H1 against the proximity bound", "pooled RSI", null=null, bound_median=bound[column].median(), share_above=float((ref[column] > other)[ok].mean()),
        **S.paired_test(ref[column], other, "greater", n_boot=B))


# 2. reliability
def icc21(m):
    n, grand = len(m), m.mean()
    between = 2 * ((m.mean(1) - grand) ** 2).sum() / (n - 1)
    scans = n * ((m.mean(0) - grand) ** 2).sum()
    error = ((m - m.mean(1, keepdims=True) - m.mean(0) + grand) ** 2).sum() / (n - 1)
    return (between - error) / (between + error + 2 * (scans - error) / n)


def reliability(item, null, first, second):
    pair = pd.concat([first, second], axis=1, keys=["first", "second"]).dropna()
    m, d = pair.to_numpy(), (pair.second - pair["first"]).to_numpy()
    rng = np.random.default_rng(2026)
    boot = [icc21(m[rng.integers(0, len(m), len(m))]) for _ in range(B)]
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    add("reliability", item, null=null, n=len(m), median=float(np.median(d)), first_median=pair["first"].median(), second_median=pair.second.median(),
        p=S.paired_test(pair.second, pair["first"], n_boot=B)["p"], icc=icc21(m), icc_lo=low, icc_hi=high, within_sd=d.std(ddof=1) / np.sqrt(2),
        loa_lo=d.mean() - 1.96 * d.std(ddof=1), loa_hi=d.mean() + 1.96 * d.std(ddof=1), spearman=spearmanr(m[:, 0], m[:, 1])[0])


retest = read(R100, "retest_rsi.csv").set_index("sid")
nsd1 = read(F100, "external_nsd.csv")
nsd1 = nsd1[nsd1.method == "csd"].set_index("sid")
nsd2 = read(R100, "external_nsd_run2.csv")
nsd2 = nsd2[nsd2.method == "csd"].set_index("sid")
for null, column in NULLS.items():
    reliability("HCP retest, reference", null, ref[column].reindex(retest.index), retest[column])
    reliability("NSD run 1 and run 2, CSD", null, nsd1[column], nsd2[column].reindex(nsd1.index))

# 3. does the gain in ACC predict the gain in RSI across subjects?
for n_train, classical, learned, variants in ((12, read(R12, "protocols.csv"), read(R12, "learned.csv"), ("path", "voxel")),
                                              (100, read(R100, "protocols.csv"), read(F100, "learned.csv"), ("path", "voxel", "fodnet"))):
    csd = classical[classical.method == "csd"]
    for protocol in ("P1", "P2", "P3"):
        base = csd[csd.protocol == protocol].set_index("sid")
        for variant in variants:
            net = learned[(learned.protocol == protocol) & (learned.variant == variant)].groupby("sid")[["acc", *NULLS.values()]].agg(all_seeds)
            for null, column in NULLS.items():
                gain = pd.concat([net.acc - base.acc.reindex(net.index), net[column] - base[column].reindex(net.index)], axis=1).dropna()
                rho, p = spearmanr(gain.iloc[:, 0], gain.iloc[:, 1])
                rng = np.random.default_rng(2026)
                boot = [spearmanr(*gain.to_numpy()[rng.integers(0, len(gain), len(gain))].T)[0] for _ in range(2000)]
                add("ACC gain against RSI gain", variant, null=null, protocol=protocol, n_train=n_train, n=len(gain), median=rho, p=p,
                    ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5))

# 4. streamline length and counts
classical, learned = read(R12, "protocols.csv"), read(R12, "learned.csv")
for method, item in (("msmt_csd", "reference"), ("proximity", "proximity bound")):
    f = h1[h1.method == method]
    add("length and counts", item, protocol="REF", n=len(f), length_mm=f.length_median.median(), n_pairs=f.n_pairs.median(), n_valid=f.n_valid.median())
for protocol in ("P1", "P2", "P3"):
    for item, f in (("csd", classical[(classical.protocol == protocol) & (classical.method == "csd")].set_index("sid")),
                    *((v, learned[(learned.protocol == protocol) & (learned.variant == v)].groupby("sid")[["length_median", "n_pairs", "n_valid"]].mean()) for v in ("path", "voxel"))):
        add("length and counts", item, protocol=protocol, n_train=12, n=len(f), length_mm=f.length_median.median(), n_pairs=f.n_pairs.median(), n_valid=f.n_valid.median())

# 5. the two signal-input networks with 100 training subjects
classical, learned = read(R100, "protocols.csv"), read(R100, "learned.csv")
for protocol in ("P1", "P2", "P3"):
    base = classical[(classical.protocol == protocol) & (classical.method == "csd")].set_index("sid")
    for variant in ("signal", "mlp"):
        net = learned[(learned.protocol == protocol) & (learned.variant == variant)].groupby("sid")[["acc", *NULLS.values()]].agg(all_seeds)
        for label, null, column in (("RSI", "straight-line", "rsi_ree_all"), ("RSI", "geodesic", "rsi_ree_geodesic_all"), ("ACC", "", "acc")):
            add("signal-input networks", f"{label} {variant} - csd", null=null, protocol=protocol, n_train=100, **S.paired_test(net[column], base[column].reindex(net.index), n_boot=B))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "reliability_and_links.csv"), index=False)
with pd.option_context("display.width", 230, "display.max_rows", 200, "display.max_columns", 40):
    for part, f in out.groupby("part", sort=False):
        print("\n##", part)
        print(f.drop(columns="part").dropna(axis=1, how="all").round(4).to_string(index=False))
