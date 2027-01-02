"""Synthetic V1-V3 connections with known ends, scored with both nulls: calibration and known changes.

  run     draws and scores the connections of every test subject, in outputs/analyses/known_connections/
  stats   known_connections.csv

Input: the prepared scans, and the scores of the main runs (RESULTS_ROOT) for the mix of area pairs.
Run: python analyses/known_connections.py run | stats
"""

import json
import sys
from functools import cache

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from common import N_BOOT, PAIRS, RESULTS, RUNS, Subject, Tract
from common import load_settings, read_scores, rsi_scores, run_all, surrogate_errors, subject_list, write_results
from retinopath import metrics, stats
from retinopath.core import save_json

STORE = RESULTS / "known_connections"
COUNT = 3000  # connections per condition
SPREAD, REACH, SCALE = 4.0, 30, 5  # mm: displacement of ordered ends; reach and decay of connections by proximity
AREAS = ((1, 2), (2, 3), (1, 3))
NULL_NAMES = ("straight", "geodesic")
CHANGES = ("redrawn", "more ordered", "fewer ordered", "smaller displacement", "larger displacement")
CHANGES += ("chance: more straight", "chance: more surface", "chance: all straight", "chance: all surface")
CHANGES += ("pairs: CSD", "pairs: network", "shorter", "longer")
CHANGES += ("longer 40%", "longer 40%, straight", "longer 40%, surface")
CHANGED_LENGTH = {"shorter": -0.25, "longer": 0.25} | {
    f"longer 40%{kind}": 0.4 for kind in ("", ", straight", ", surface")
}


@cache
def pair_mixes():
    """Median share of each area pair among the streamlines of the reference, and of CSD and FODRefine-path on P3."""
    tables = (
        read_scores(RUNS[12], "h1_reference.csv").query("method == 'msmt_csd'"),
        read_scores(RUNS[12], "protocols.csv").query("method == 'csd' and protocol == 'P3'"),
        read_scores(RUNS[12], "learned.csv").query("variant == 'path' and protocol == 'P3'"),
    )
    mixes = []
    for table in tables:
        counts = table.groupby("sid")[[f"n_{pair}" for pair in PAIRS]].mean()
        share = counts.div(counts.sum(axis=1), axis=0).median()
        mixes.append(tuple(share / share.sum()))
    return mixes


def mixture(ordered, straight=0.5, mix=None, spread=SPREAD):
    """Ordered connections, and others by proximity: a share `straight` by straight-line, the rest by surface distance."""
    mix = mix or pair_mixes()[0]
    rest = 1 - ordered
    return [
        ("ordered", ordered, mix, spread),
        ("straight", rest * straight, mix, 0),
        ("surface", rest * (1 - straight), mix, 0),
    ]


def even_mixture():
    """40% ordered connections, and 30% by each kind of proximity."""
    mix = pair_mixes()[0]
    return [("ordered", 0.4, mix, SPREAD), ("straight", 0.3, mix, 0), ("surface", 0.3, mix, 0)]


def conditions():
    """{condition: [(kind, share of connections, mix of area pairs, spread)]}; the order fixes the random numbers."""
    reference, csd, network = pair_mixes()
    plan = {f"calibration|{s}": [("ordered", 1.0, reference, float(s))] for s in (0, 2, 4, 6, 8, 10, 15, 20)}
    plan["calibration|random"] = [("random", 1.0, reference, 0)]
    changes = {
        "baseline": mixture(0.6),
        "redrawn": mixture(0.6),
        "more ordered": mixture(0.6 + 0.05),
        "fewer ordered": mixture(0.6 - 0.05),
        "smaller displacement": mixture(0.6, spread=SPREAD - 1),
        "larger displacement": mixture(0.6, spread=SPREAD + 1),
        "chance: more straight": mixture(0.6, straight=0.75),
        "chance: more surface": mixture(0.6, straight=0.25),
        "pairs: CSD": mixture(0.6, mix=csd),
        "pairs: network": mixture(0.6, mix=network),
        "chance: all straight": mixture(0.6, straight=1.0),
        "chance: all surface": mixture(0.6, straight=0.0),
        "shorter": mixture(0.6),
        "longer": mixture(0.6),
        "longer 40%": mixture(0.6),
        "longer 40%, straight": mixture(0.6, straight=1.0),
        "longer 40%, surface": mixture(0.6, straight=0.0),
    }
    plan |= {f"change|{name}": parts for name, parts in changes.items()}
    for share in (0.4, 0.8):
        plan[f"swap|{share} straight"] = mixture(share, straight=1.0)
        plan[f"swap|{share} surface"] = mixture(share, straight=0.0)
    return plan


class SyntheticSubject(Subject):
    """Draws connections with the maps of one half of the pRF runs (`wiring`) and scores them with the other (`key`)."""

    def __init__(self, sid):
        super().__init__(sid)
        anat = self.anat
        wiring, self.key = (metrics.get_key(anat, self.cfg, fit) for fit in (1, 2))
        valid = wiring["valid"] & self.key["valid"]
        position = np.stack([wiring["x"], wiring["y"]], 1)
        self.members = {
            (hemi, area): np.flatnonzero(valid & (anat["hemi"] == hemi) & (anat["area"] == area))
            for hemi in (0, 1)
            for area in (1, 2, 3)
        }
        self.blocks = {}
        for hemi in (0, 1):
            for low, high in AREAS:
                first, second = self.members[hemi, low], self.members[hemi, high]
                if len(first) and len(second):
                    self.blocks[hemi, low, high] = dict(
                        correct=np.linalg.norm(position[first][:, None] - position[second][None], axis=2).argmin(1),
                        straight=np.linalg.norm(anat["verts"][first][:, None] - anat["verts"][second][None], axis=2),
                        surface=self.graph.table(first, second).astype(np.float32),
                        within=self.graph.table(second, second).astype(np.float32),
                    )

    def draw_kind(self, rng, kind, count, mix, spread):
        """Lower-area end, higher-area end, area pair, and distance of the higher end from the correct vertex (mm)."""
        parts = []
        for (low, high), number in zip(AREAS, np.round(np.array(mix) * count).astype(int)):
            hemis = [hemi for hemi in (0, 1) if (hemi, low, high) in self.blocks]
            if not hemis:  # one test subject has no valid vertices in one of the two areas
                continue
            sizes = np.array([len(self.members[hemi, low]) for hemi in hemis], float)
            for hemi, n in zip(hemis, rng.multinomial(number, sizes / sizes.sum())):
                first, second = self.members[hemi, low], self.members[hemi, high]
                block = self.blocks[hemi, low, high]
                row = rng.integers(len(first), size=n)
                correct = block["correct"][row]
                if kind == "random":
                    column = rng.integers(len(second), size=n)
                elif kind == "ordered" and spread == 0:
                    column = correct
                else:
                    if kind == "ordered":
                        weight = np.exp(-block["within"][correct].astype(float) ** 2 / (2 * spread**2))
                    else:
                        distance = block[kind][row]
                        weight = np.where(distance <= REACH, np.exp(-distance.astype(float) / SCALE), 0)
                    keep = weight.sum(1) > 0
                    row, correct = row[keep], correct[keep]
                    cumulative = np.cumsum(weight[keep], 1)
                    column = (cumulative < (rng.random(len(row)) * cumulative[:, -1])[:, None]).sum(1)
                pair = np.full(len(row), low * 10 + high)
                parts.append((first[row], second[column], pair, block["within"][correct, column]))
        return [np.concatenate(part) for part in zip(*parts)] if parts else [np.zeros(0, int)] * 3 + [np.zeros(0)]

    def draw(self, seed, parts, change=0):
        """Connections of a condition; `change` is the relative change of the median distance between their ends."""
        rng = np.random.default_rng([self.cfg.seed, seed, int(self.sid)])
        drawn = [self.draw_kind(rng, kind, int(round(share * COUNT)), *rest) for kind, share, *rest in parts]
        if change and len(drawn[0][0]):
            drawn = [self.change_length(rng, part, change) if len(part[0]) else part for part in drawn]
        return [np.concatenate(part) for part in zip(*drawn)]

    def change_length(self, rng, connections, change):
        """Resample with weights exp(k * distance / mean); bisection finds the k that gives the wanted median."""
        verts = self.anat["verts"]
        distance = np.linalg.norm(verts[connections[0]] - verts[connections[1]], axis=1)
        target, low, high, order = np.median(distance) * (1 + change), -5.0, 5.0, np.argsort(distance)
        for _ in range(40):
            k = (low + high) / 2
            weight = np.exp(k * distance / distance.mean())
            cumulative = np.cumsum(weight[order])
            median = distance[order][np.searchsorted(cumulative, cumulative[-1] / 2)]
            low, high = (k, high) if median < target else (low, k)
        picked = rng.choice(len(distance), len(distance), p=weight / weight.sum())
        return [values[picked] for values in connections]

    def draw_all(self, names=None):
        """Yields (condition, connections) for the named conditions."""
        for index, (name, parts) in enumerate(conditions().items()):
            if names is None or name in names:
                yield name, self.draw(index, parts, CHANGED_LENGTH.get(name.split("|")[1], 0))


def score(subject, connections):
    a, b, pair, displacement = connections
    if not len(a):
        return dict(n=0)
    tract, verts = Tract(subject, a, b, pair), subject.anat["verts"]
    nulls = surrogate_errors(subject, tract)
    distance = np.linalg.norm(verts[a] - verts[b], axis=1)
    out = dict(n=len(a), displacement=float(np.median(displacement)), distance=float(np.median(distance)))
    out |= {key.replace("_all", ""): value for key, value in rsi_scores(tract, nulls).items()}
    for name, null in nulls.items():
        full = np.isfinite(null).all(1)
        out[f"{name}_share"] = float(full.mean())
        out[f"{name}_error"] = float(np.median(tract.error[full])) if full.any() else None
    return out


def run(sid):
    path = STORE / f"{sid}.json"
    if not path.exists():
        subject = SyntheticSubject(sid)
        rows = {name: score(subject, connections) for name, connections in subject.draw_all()}
        rows["swap|0.4 mixed"] = score(subject, subject.draw(999, even_mixture()))
        save_json(dict(sid=sid, rows=rows), path)


def signed_rank_p(values):
    """Two-sided Wilcoxon signed-rank p of every row (normal approximation)."""
    n = values.shape[1]
    total = (rankdata(np.abs(values), axis=1) * (values > 0)).sum(1)
    return 2 * norm.sf(np.abs(total - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24))


def group_rows(table, names):
    """`table(condition, column)` holds one value per subject."""
    test = lambda first, second=None: stats.paired_test(first, second, n_boot=N_BOOT)
    switches = {
        0.4: ("swap|0.4 surface", "swap|0.4 straight"),
        0.6: ("change|chance: all surface", "change|chance: all straight"),
        0.8: ("swap|0.8 surface", "swap|0.8 straight"),
    }
    for name in names:
        part, item = name.split("|")
        for null in NULL_NAMES:
            values = table(name, null).dropna()
            result = {key: test(values)[key] for key in ("n", "median", "ci_lo", "ci_hi")}
            yield dict(part=part, item=item, null=null) | result | dict(
                q1=values.quantile(0.25),
                q3=values.quantile(0.75),
                displacement_mm=table(name, "displacement").median(),
                distance_mm=table(name, "distance").median(),
                scored_share=table(name, f"{null}_share").median(),
                endpoint_error=table(name, f"{null}_error").median(),
                **{pair: table(name, f"{null}_{pair}").median() for pair in PAIRS},
            )
    for share, (first, second) in switches.items():
        for null in NULL_NAMES:
            result = test(table(first, null), table(second, null))
            yield dict(part="full swap", item=share, null=null) | {
                key: result[key] for key in ("n", "median", "ci_lo", "ci_hi", "p")
            }
    changed = {item: (f"change|{item}", "change|baseline") for item in CHANGES}
    rng = np.random.default_rng(load_settings().seed)
    for item, pair in (changed | {f"complete switch, {share}": pair for share, pair in switches.items()}).items():
        yield dict(part="rule", item=item) | rule_shares(
            rng, *(table(pair[0], n) - table(pair[1], n) for n in NULL_NAMES)
        )
    rows = [
        dict(part="contrast to baseline", item=item, null=null) | test(table(name, null), table(base, null))
        for item, (name, base) in changed.items()
        for null in NULL_NAMES
    ]
    yield from (row | dict(p_holm=p) for row, p in zip(rows, stats.correct([row["p"] for row in rows])))
    for first, second in (("straight", "mixed"), ("surface", "mixed"), ("surface", "straight")):
        for null in NULL_NAMES:
            result = test(table(f"swap|0.4 {first}", null), table(f"swap|0.4 {second}", null))
            yield dict(part="40% ordered", item=f"{first} - {second}", null=null) | result


def rule_shares(rng, straight, geodesic, draws=2000):
    """Share of bootstrap samples that meet the decision rule, and that are significant with the straight-line null."""
    change = np.stack([straight.to_numpy(), geodesic.to_numpy()])
    change = change[:, np.isfinite(change).all(0)]
    sample = rng.integers(change.shape[1], size=(draws, change.shape[1]))
    samples = [values[sample] for values in change]
    significant = [signed_rank_p(values) < 0.05 for values in samples]
    medians = np.array([np.median(values, 1) for values in samples])
    large = (np.sign(medians[0]) == np.sign(medians[1])) & (np.abs(medians).min(0) >= 0.02)
    met = significant[0] & significant[1] & large
    return dict(n=change.shape[1], rule_met=met.mean(), straight_line_alone=significant[0].mean())


def group_statistics():
    data = {sid: json.loads((STORE / f"{sid}.json").read_text())["rows"] for sid in subject_list()}
    table = lambda name, column: pd.Series({sid: rows[name].get(column) for sid, rows in data.items()}, dtype=float)
    write_results(pd.DataFrame(group_rows(table, list(conditions()))), "known_connections.csv")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_all(run, subject_list())
    else:
        group_statistics()
