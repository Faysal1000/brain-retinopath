"""Paths, settings and helpers shared by the scripts of this folder."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # the scripts run one process per core
import numpy as np
import pandas as pd

from retinopath import metrics, pipeline
from retinopath.core import atomic, load_config

REPO = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("ANALYSES_OUT", REPO / "outputs/analyses"))  # group results
SCORES = Path(os.environ.get("RESULTS_ROOT", REPO / "outputs/scores/main_run"))  # scores per person of the main runs
SEPARATE = REPO / "outputs/separate_run"
SUBJECTS = Path(os.environ.get("RETINO_SUBJECTS", REPO / "outputs_train12/subjects.json"))

RUNS = {12: SCORES / "train12", 35: SCORES / "train35", 100: SCORES / "train100"}  # by number of training subjects
FODNET_RUN = SCORES / "train100_fodnet"
CORE = ["P1", "P2", "P3"]
SWEEPS = ["D64", "D32", "D12", "V20", "V25", "N30", "N15", "N10", "N7"]
PAIRS = ("V1-V2", "V2-V3", "V1-V3")
NULLS = {"straight-line": "rsi_ree_all", "geodesic": "rsi_ree_geodesic_all"}
N_BOOT = 10_000
MINIMUM = 0.02  # smallest median change in RSI that counts
NETWORKS = [f"net100_{name}_s{seed}" for name in ("path", "voxel") for seed in (0, 1, 2)]
NETWORKS += ["net100_fodnet_s0", "net100_signal_s0", "net100_mlp_s0"]


def seed_mean(values):
    """Mean over the training seeds, missing when one seed is missing."""
    return values.mean(skipna=False)


def without_seed(method):
    return method.str.replace(r"_s\d$", "", regex=True)


def read_scores(run, name):
    """Score table of a main run; `variant` is the method without `net_` and without the seed."""
    table = pd.read_csv(run / name)
    table["variant"] = table.method.str.extract(r"net_(.*)_s\d+")[0].fillna(table.method)
    return table


def seed_means(table, columns, keys=("sid", "protocol")):
    """Scores with the training seeds averaged, one column per method."""
    return table.groupby([*keys, "variant"])[columns].agg(seed_mean).unstack("variant")


def recovery(acc, rsi, reference, variant, minimum=0.02):
    """Recovered share of the CSD loss in ACC and in RSI, for subjects and protocols that lose at least `minimum` RSI."""
    lost = rsi.index.get_level_values("sid").map(reference).to_numpy() - rsi.csd
    gained = {"acc": (acc[variant] - acc.csd) / (1 - acc.csd), "rsi": (rsi[variant] - rsi.csd) / lost}
    shares = pd.DataFrame(gained)
    return shares.where(lost >= minimum).replace([np.inf, -np.inf], np.nan).dropna()


def recovery_ratio(gain, loss, seed=2026):
    """Median gain divided by median loss, with a bootstrap interval over subjects."""
    gain, loss = np.asarray(gain), np.asarray(loss)
    sample = np.random.default_rng(seed).integers(0, len(gain), (N_BOOT, len(gain)))
    low, high = np.percentile(np.median(gain[sample], axis=1) / np.median(loss[sample], axis=1), [2.5, 97.5])
    medians = dict(median_gain=np.median(gain), median_loss=np.median(loss))
    return medians | dict(ratio=np.median(gain) / np.median(loss), ci_lo=low, ci_hi=high)


def at_fixed_mix(within, counts):
    """Mean of the differences within area pairs, weighted by the streamline counts; one column per pair in both."""
    return (within * counts.div(counts.sum(axis=1), axis=0)).sum(axis=1, skipna=False)


def rule_met(p_holm, medians):
    """The decision rule: significant with both nulls, one sign, and medians of at least MINIMUM."""
    return (p_holm < 0.05).all() and np.sign(medians).nunique() == 1 and medians.abs().min() >= MINIMUM


def write_results(table, name, **options):
    atomic(RESULTS / name, lambda path: table.to_csv(path, index=False, **options))


def load_settings():
    return load_config(False, REPO / "config.yaml")


def session(sid, scan="3t"):
    return pipeline.session(sid, "7T" if scan == "7t" else "3T")


def subject_list(name="test"):
    """`test`, or `t7` for the 40 test subjects with a 7T scan."""
    return [str(sid) for sid in json.loads(SUBJECTS.read_text())[name]]


class Subject:
    """Settings, anatomy, retinotopic key and surface distances of one subject, from a scan that the main code prepared."""

    def __init__(self, sid, scan="3t"):
        self.sid, self.cfg = sid, load_settings()
        self.anat = pipeline.load_anat(self.cfg, session(sid, scan))
        self.key, self.graph = metrics.get_key(self.anat, self.cfg), metrics.Geodesic(self.anat)


class Tract:
    """The streamlines of a tractogram with two valid ends.

    `errors` are the visual-field distance, the log eccentricity ratio and the polar angle difference of the ends.
    """

    def __init__(self, subject, a, b, pair, length=None, key=None):
        self.key = key or subject.key
        valid = self.key["valid"][a] & self.key["valid"][b]
        self.a, self.b, self.pair = a[valid], b[valid], pair[valid]
        self.length = None if length is None else length[valid]
        self.errors = metrics.endpoint_error(self.key, self.a, self.b)
        self.error = self.errors[0]


def surrogate_errors(subject, tract, rng=None, cfg=None):
    """Errors of the surrogates matched by straight-line and by surface distance, drawn in this order."""
    cfg = cfg or subject.cfg
    rng = rng or np.random.default_rng(cfg.seed)
    graphs = {"straight": None, "geodesic": subject.graph}
    data = subject.anat, tract.key, tract.a, tract.b, cfg, rng
    return {name: metrics.null_error(*data, graph)[0] for name, graph in graphs.items()}


def rsi_scores(tract, nulls):
    """RSI of all streamlines and of each area pair, for every kind of surrogates."""
    scores = {f"{name}_all": metrics.rsi(tract.error, null) for name, null in nulls.items()}
    for code, pair in metrics.PAIRS.items():
        chosen = tract.pair == code
        scores |= {f"{name}_{pair}": metrics.rsi(tract.error[chosen], null[chosen]) for name, null in nulls.items()}
    return scores


def other_maps(subject, count=5):
    """{person: key} with the pRF maps of other test subjects."""
    test = sorted(sid for sid in subject_list() if sid != subject.sid)
    chosen = np.random.default_rng([subject.cfg.seed, int(subject.sid)]).choice(test, count, replace=False)
    keys = {}
    for other in chosen:
        stored = np.load(pipeline.sdir(subject.cfg, session(other)) / "anat.npz")
        maps = {name: stored[name] for name in ("prf_ang", "prf_ecc", "prf_r2")}
        keys[other] = metrics.get_key(subject.anat, subject.cfg, group=maps)
    return keys


def load_ends(run, sid):
    """Tractograms of a run of separate_run.py; an array is read when it is used."""
    return np.load(SEPARATE / f"tracts/{run}/{sid}.npz")


def streamline_ends(ends, job):
    """Lower-area end, higher-area end, area pair and length of the tractogram `protocol|method|threshold`."""
    return [ends[f"{job}|{name}"] for name in ("a", "b", "pair", "length")]


def scored_subjects():
    """The test subjects with a reference RSI."""
    table = pd.read_csv(SEPARATE / "scores.csv.gz").query("method == 'msmt_csd' and threshold == 0.7")
    return sorted(table.dropna(subset=["rsi_straight"]).sid.astype(str))


def read_folder(folder):
    """All tables of a folder with one file per subject."""
    return pd.concat([pd.read_csv(path) for path in sorted(Path(folder).glob("*.csv"))], ignore_index=True)


def save_rows(rows, path, sid):
    atomic(path, lambda temporary: pd.DataFrame(rows).assign(sid=sid).to_csv(temporary, index=False))


def run_all(function, subjects, workers=7):
    """Results of function(sid) for every subject, computed in parallel."""
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(function, subjects):
            results.append(result)
            print(f"{len(results)}/{len(subjects)}", flush=True)
    return results
