"""FOD-Net comparison and robustness analyses from the per-subject result files.

1. FOD-Net (Zeng et al. 2022, re-implemented; `net_fodnet_s0`) in the 100-subject run. Inputs: fodnet_train100/results
   (the 100-subject result files kept with FOD-Net; every non-FOD-Net row equals outputs_train100/results/learned.csv)
   plus outputs_train100/results/protocols.csv and h1_reference.csv. Paired two-sided Wilcoxon signed-rank tests over
   test subjects (stats.paired_test, bootstrap CI of the median, B = 10,000) of FOD-Net against CSD, FODRefine-path and
   FODRefine-voxel (both averaged over their three seeds within subject) for RSI, ACC and path error on P1-P3.
   Holm correction over these 27 tests (exploratory family). External: FOD-Net - CSD and
   FOD-Net - FODRefine-path on acquired HCP 7T diffusion (40) and NSD (8), descriptive.
   Recovery on P3: ratio of the median paired RSI gain over CSD to the median own-subject loss, percentile bootstrap
   over subjects (B = 10,000, seed 2026), as in seed_and_ratio_stats.py. Recovery of ACC and of RSI per subject as in
   the H2 test (cells with an RSI loss >= 0.02), medians over subjects, for FOD-Net and FODRefine-voxel.
2. H2 threshold sensitivity (12-subject run): the H2 test (recovery of ACC > recovery of RSI,
   FODRefine-voxel, one-sided Wilcoxon) repeated with the minimum RSI loss 0.01, 0.02 (main analysis), 0.03 and 0.05.
3. Scored share (12-subject run): share of V1-V3 streamlines with both ends at valid pRF vertices (n_all / n_pairs),
   per method and protocol; for FODRefine-path - CSD on P1-P3, Spearman correlation over subjects between the change
   in share and the change in RSI, and the RSI difference in subjects whose share changed by less than 0.01.
   The share with a full surrogate set (applied inside the RSI) is not stored in the result files.
Outputs: analyses/fodnet_tests.csv, fodnet_recovery.csv, h2_threshold.csv, scored_share.csv, scored_share_tests.csv.
Run: python fodnet_and_robustness.py (project .venv)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("RESULTS_ROOT", os.path.dirname(HERE))  # folder with run/, outputs_train35/, outputs_train100/, fodnet_train100/ (see analyses/README.md)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))  # this repository's src/
from retinopath import stats as S  # noqa: E402

B, SEED = 10_000, 2026
F100 = os.path.join(ROOT, "fodnet_train100", "results")
R100 = os.path.join(ROOT, "outputs_train100", "results")
R12 = os.path.join(ROOT, "run", "results")
OUT = os.environ.get("ANALYSES_OUT", HERE)
PROTOCOLS = ("P1", "P2", "P3")


def seed_mean(df, variant, col):
    sub = df[df.method.str.fullmatch(rf"net_{variant}_s\d")]
    return sub.groupby(["sid", "protocol"])[col].mean().rename(variant)


def wide(learned, classical, col, variants=("fodnet", "path", "voxel")):
    parts = [seed_mean(learned, v, col) for v in variants]
    csd = classical[classical.method == "csd"].set_index(["sid", "protocol"])[col].rename("csd")
    return pd.concat(parts + [csd], axis=1).reset_index()


# ---------- 1. FOD-Net, 100 training subjects ----------
learned = pd.read_csv(os.path.join(F100, "learned.csv"))
classical = pd.read_csv(os.path.join(R100, "protocols.csv"))
reference = pd.read_csv(os.path.join(R100, "h1_reference.csv"))
ref_rsi = reference[reference.method == "msmt_csd"].set_index("sid").rsi_ree_all
pe = pd.read_csv(os.path.join(F100, "path_error.csv"))

tables = {"RSI": wide(learned, classical, "rsi_ree_all"), "ACC": wide(learned, classical, "acc"),
          "path error (mm)": wide(pe, pe, "path_err_mm")}
rows = []
for metric, t in tables.items():
    for protocol in PROTOCOLS:
        g = t[t.protocol == protocol]
        for other in ("csd", "path", "voxel"):
            r = S.paired_test(g["fodnet"], g[other], "two-sided", n_boot=B)
            rows.append(dict(analysis="FOD-Net, 100 training subjects", metric=metric, protocol=protocol,
                             contrast=f"FOD-Net - {other}", **r))
tests = pd.DataFrame(rows)
tests["p_holm"] = S.correct(tests.p, "holm")

ext = []
for name, f in (("HCP 7T", "external_7t.csv"), ("NSD", "external_nsd.csv")):
    e = pd.read_csv(os.path.join(F100, f))
    w = pd.concat([seed_mean(e, "fodnet", "rsi_ree_all"), seed_mean(e, "path", "rsi_ree_all"),
                   e[e.method == "csd"].set_index(["sid", "protocol"]).rsi_ree_all.rename("csd")], axis=1)
    for other in ("csd", "path"):
        r = S.paired_test(w["fodnet"], w[other], "two-sided", n_boot=B)
        ext.append(dict(analysis=f"FOD-Net external, {name}", metric="RSI", protocol="acquired",
                        contrast=f"FOD-Net - {other}", **r, p_holm=np.nan))
    for m in ("fodnet", "path", "csd"):
        ext.append(dict(analysis=f"median, {name}", metric="RSI", protocol="acquired", contrast=m,
                        n=int(w[m].notna().sum()), median=float(w[m].median())))
tests = pd.concat([tests, pd.DataFrame(ext)], ignore_index=True)
med = []
for metric, t in tables.items():
    for protocol in PROTOCOLS:
        g = t[t.protocol == protocol]
        for m in ("csd", "fodnet", "path", "voxel"):
            med.append(dict(analysis="median, 100 training subjects", metric=metric, protocol=protocol, contrast=m,
                            n=int(g[m].notna().sum()), median=float(g[m].median())))
tests = pd.concat([tests, pd.DataFrame(med)], ignore_index=True)
tests.to_csv(os.path.join(OUT, "fodnet_tests.csv"), index=False)

rec = []
rsi, acc = tables["RSI"], tables["ACC"]
for variant in ("fodnet", "path", "voxel"):
    d = rsi[rsi.protocol == "P3"].set_index("sid")[[variant, "csd"]].join(ref_rsi.rename("ref"), how="inner").dropna()
    gain, loss = (d[variant] - d.csd).to_numpy(), (d.ref - d.csd).to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), (B, len(d)))
    ratios = np.median(gain[idx], axis=1) / np.median(loss[idx], axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    # H2-style recoveries over P1-P3 (cells with an RSI loss >= 0.02), median per subject, then median over subjects
    j = rsi.merge(acc, on=["sid", "protocol"], suffixes=("_rsi", "_acc"))
    j["ref"] = j.sid.map(ref_rsi)
    lost = j.ref - j.csd_rsi
    j["rec_rsi"] = ((j[f"{variant}_rsi"] - j.csd_rsi) / lost).where(lost >= 0.02)
    j["rec_acc"] = (j[f"{variant}_acc"] - j.csd_acc) / (1 - j.csd_acc)
    j = j.replace([np.inf, -np.inf], np.nan)
    both = j.rec_rsi.notna() & j.rec_acc.notna()
    per = j[both].groupby("sid")[["rec_acc", "rec_rsi"]].median()
    h2 = S.paired_test(per.rec_acc, per.rec_rsi, "greater", n_boot=B)
    rec.append(dict(n_train=100, method=variant, protocol="P3", n=len(d), median_gain=np.median(gain),
                    median_loss=np.median(loss), ratio=np.median(gain) / np.median(loss), ci_lo=lo, ci_hi=hi,
                    h2_n=len(per), rec_acc_median=per.rec_acc.median(), rec_rsi_median=per.rec_rsi.median(),
                    h2_diff_median=h2["median"], h2_p_one_sided=h2["p"]))
pd.DataFrame(rec).to_csv(os.path.join(OUT, "fodnet_recovery.csv"), index=False)

# ---------- 2. H2 threshold sensitivity, 12 training subjects ----------
l12 = pd.read_csv(os.path.join(R12, "learned.csv"))
c12 = pd.read_csv(os.path.join(R12, "protocols.csv"))
r12 = pd.read_csv(os.path.join(R12, "h1_reference.csv"))
r12 = r12[r12.method == "msmt_csd"].set_index("sid").rsi_ree_all
l12["variant"] = l12.method.str.extract(r"net_(.*)_s\d+")[0]
all_seeds = lambda values: values.mean(skipna=False)  # noqa: E731  (as in notebook 09)
vox = l12[l12.variant == "voxel"].groupby(["sid", "protocol"])[["acc", "rsi_ree_all"]].agg(all_seeds)
csd12 = c12[c12.method == "csd"].set_index(["sid", "protocol"])
h2rows = []
for thr in (0.01, 0.02, 0.03, 0.05):
    j = vox.join(csd12[["acc", "rsi_ree_all"]], rsuffix="_csd", how="inner").reset_index()
    j["rsi_ref"] = j.sid.map(r12)
    j["rec_acc"] = (j.acc - j.acc_csd) / (1 - j.acc_csd)
    lost = j.rsi_ref - j.rsi_ree_all_csd
    j["rec_rsi"] = ((j.rsi_ree_all - j.rsi_ree_all_csd) / lost).where(lost >= thr)
    j = j[j.protocol.isin(PROTOCOLS)].replace([np.inf, -np.inf], np.nan)
    both = j.rec_acc.notna() & j.rec_rsi.notna()
    j[["rec_acc", "rec_rsi"]] = j[["rec_acc", "rec_rsi"]].where(both)
    per = j.groupby("sid")[["rec_acc", "rec_rsi"]].median()
    r = S.paired_test(per.rec_acc, per.rec_rsi, "greater", n_boot=B)
    h2rows.append(dict(min_rsi_loss=thr, cells_dropped=int((~both).sum()), cells=len(j), **r))
pd.DataFrame(h2rows).to_csv(os.path.join(OUT, "h2_threshold.csv"), index=False)

# ---------- 3. Scored share, 12 training subjects ----------
share_rows = []
frames = [c12[c12.protocol.isin(PROTOCOLS)], l12[l12.protocol.isin(PROTOCOLS)].assign(method=lambda d: "FODRefine-" + d.variant)]
for f in frames:
    f = f.assign(share=f.n_all / f.n_pairs)
    for (protocol, method), g in f.groupby(["protocol", "method"]):
        s = g.groupby("sid").share.mean()
        share_rows.append(dict(protocol=protocol, method=method, n=len(s), median_share=s.median(),
                               q1=s.quantile(0.25), q3=s.quantile(0.75)))
ref_full = pd.read_csv(os.path.join(R12, "h1_reference.csv"))
for method, g in ref_full.groupby("method"):
    s = (g.n_all / g.n_pairs)
    share_rows.append(dict(protocol="REF", method=method, n=len(s), median_share=s.median(), q1=s.quantile(0.25), q3=s.quantile(0.75)))
pd.DataFrame(share_rows).to_csv(os.path.join(OUT, "scored_share.csv"), index=False)

st = []
path12 = l12[l12.variant == "path"].assign(share=lambda d: d.n_all / d.n_pairs).groupby(["sid", "protocol"])[["share", "rsi_ree_all"]].mean()
csd_s = csd12.assign(share=csd12.n_all / csd12.n_pairs)[["share", "rsi_ree_all"]]
d = path12.join(csd_s, rsuffix="_csd", how="inner").reset_index()
for protocol in PROTOCOLS:
    g = d[d.protocol == protocol].dropna()
    ds, dr = g.share - g.share_csd, g.rsi_ree_all - g.rsi_ree_all_csd
    rho, p = spearmanr(ds, dr)
    small = g[ds.abs() < 0.01]
    r_small = S.paired_test(small.rsi_ree_all, small.rsi_ree_all_csd, "two-sided", n_boot=B)
    r_share = S.paired_test(g.share, g.share_csd, "two-sided", n_boot=B)
    st.append(dict(protocol=protocol, n=len(g), share_diff_median=r_share["median"], share_diff_p=r_share["p"],
                   spearman_rho=rho, spearman_p=p, rsi_diff_all=float(dr.median()),
                   n_small_share_change=r_small["n"], rsi_diff_small_share_change=r_small["median"],
                   rsi_diff_small_ci_lo=r_small["ci_lo"], rsi_diff_small_ci_hi=r_small["ci_hi"], rsi_diff_small_p=r_small["p"]))
pd.DataFrame(st).to_csv(os.path.join(OUT, "scored_share_tests.csv"), index=False)
print("done")
