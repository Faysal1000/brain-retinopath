"""How the RSI responds to connections whose correct answer is known, and what the two-null rule makes of known changes.

Synthetic V1-V3 connections are drawn on each test subject's own white surface and scored like a tractogram, with both nulls
(surrogates matched by straight-line distance or by distance along the white surface). No diffusion data are used.

An ordered connection joins a random valid vertex of the lower area to the vertex of the higher area (same hemisphere) with the closest
visual-field position in the pRF fit to the FIRST half of the runs. Scoring uses the fit to the SECOND half, so the noise of the pRF
maps enters as it does for real streamlines.

A. Calibration. The higher-area end is displaced along the surface: it is drawn with probability exp(-g^2 / (2 s^2)), g = surface
   distance to the correct vertex, for s = 0 to 20 mm; in the last condition the end is a random valid vertex of the area.
B. Known changes. The baseline mixes ordered connections (s = 4 mm) with chance connections that only follow proximity, half of them
   drawn by straight-line distance, half by surface distance (p ~ exp(-d / 5 mm), up to 30 mm). Each contrast changes one property of the
   tractogram, and the change in RSI is scored with both nulls.

Every condition has 3,000 connections, split over the area pairs like the reference tractogram (contrast "area pairs": like CSD
and FODRefine-path on P3).

Usage:  python known_connections.py run SHARD N_SHARDS | stats
Needs the surfaces and segmentation fetched by uninformative_tracking.py. RETINO_CONFIG, RETINO_SUBJECTS: as there.
KNOWN_OUT: folder of the per-subject results. The statistics go to analyses/known_connections.csv.
"""
import json
import os
import sys
import time

import numpy as np

import uninformative_tracking as U

cfg = U.cfg
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("KNOWN_OUT", os.path.join(HERE, "known_connections"))
N = 3000
SPREAD = (0, 2, 4, 6, 8, 10, 15, 20)  # mm
REFERENCE_MIX, CSD_MIX, NETWORK_MIX = (0.64, 0.25, 0.11), (0.72, 0.20, 0.08), (0.63, 0.26, 0.11)  # V1-V2, V2-V3, V1-V3 (overwritten by mixes())
ORDERED, STEP, S0 = 0.6, 0.05, 4.0
PAIR = ((1, 2), (2, 3), (1, 3))


def mixes():
    """Median share of each area pair among the streamlines with valid pRF ends (stored per-subject scores)."""
    import pandas as pd

    root = os.environ["RESULTS_ROOT"]
    columns = ["n_V1-V2", "n_V2-V3", "n_V1-V3"]
    res = os.path.join(root, "run", "results")

    def share(frame):
        x = frame.groupby("sid")[columns].mean()
        m = x.div(x.sum(axis=1), axis=0).median()
        return tuple(m / m.sum())

    ref = pd.read_csv(os.path.join(res, "h1_reference.csv")).query("method == 'msmt_csd'")
    csd = pd.read_csv(os.path.join(res, "protocols.csv")).query("method == 'csd' and protocol == 'P3'")
    net = pd.read_csv(os.path.join(res, "learned.csv")).query("protocol == 'P3'")
    return share(ref), share(csd), share(net[net.method.str.match(r"net_path_s\d")])


class Subject:
    def __init__(self, sid):
        from retinopath import metrics as M

        self.anat = anat = U.anatomy(sid)
        self.graph = M.Geodesic(anat)
        self.wire, self.key = M.get_key(anat, cfg, 1), M.get_key(anat, cfg, 2)
        self.valid = self.wire["valid"] & self.key["valid"]
        self.position = np.stack([self.wire["x"], self.wire["y"]], 1)
        self.surface, self.straight, self.partner, self.members = {}, {}, {}, {}
        for hemisphere in (0, 1):
            for area in (1, 2, 3):
                self.members[hemisphere, area] = np.flatnonzero(self.valid & (anat["hemi"] == hemisphere) & (anat["area"] == area))
            for low, high in PAIR:
                first, second = self.members[hemisphere, low], self.members[hemisphere, high]
                if not len(first) or not len(second):
                    continue
                field = np.linalg.norm(self.position[first][:, None] - self.position[second][None], axis=2)
                self.partner[hemisphere, low, high] = field.argmin(1)
                self.surface[hemisphere, low, high] = self.graph.table(first, second).astype(np.float32)
                self.straight[hemisphere, low, high] = np.linalg.norm(anat["verts"][first][:, None] - anat["verts"][second][None], axis=2)
                same = self.graph.table(second, second).astype(np.float32)
                self.surface["within", hemisphere, low, high] = same

    def draw(self, rng, kind, count, mix, spread=0.0):
        """`count` connections: lower-area end, higher-area end, pair code and distance of the end from the correct vertex (mm)."""
        parts = []
        for (low, high), number in zip(PAIR, np.round(np.array(mix) * count).astype(int)):
            blocks = [h for h in (0, 1) if (h, low, high) in self.partner]
            if not blocks:  # one test subject has no valid vertices in one of the two areas
                continue
            sizes = np.array([len(self.members[h, low]) for h in blocks], float)
            for h, n in zip(blocks, rng.multinomial(number, sizes / sizes.sum())):
                first, second = self.members[h, low], self.members[h, high]
                row = rng.integers(len(first), size=n)
                target, within = self.partner[h, low, high][row], self.surface["within", h, low, high]
                if kind == "ordered" and spread == 0:
                    column = target
                elif kind == "random":
                    column = rng.integers(len(second), size=n)
                else:
                    if kind == "ordered":
                        weight = np.exp(-within[target].astype(float) ** 2 / (2 * spread**2))
                    else:
                        d = (self.straight if kind == "straight" else self.surface)[h, low, high][row]
                        weight = np.where(d <= 30, np.exp(-d.astype(float) / 5), 0)
                    keep = weight.sum(1) > 0
                    row, target, weight = row[keep], target[keep], weight[keep]
                    cumulative = np.cumsum(weight, 1)
                    column = (cumulative < (rng.random(len(row)) * cumulative[:, -1])[:, None]).sum(1)
                parts.append((first[row], second[column], np.full(len(row), low * 10 + high), within[target, column]))
        return [np.concatenate(x) for x in zip(*parts)] if parts else [np.zeros(0, int)] * 3 + [np.zeros(0)]

    def score(self, tract):
        from retinopath import metrics as M

        a, b, pair, off = tract
        if not len(a):
            return dict(n=0)
        error = M.endpoint_error(self.key, a, b)[0]
        rng = np.random.default_rng(cfg.seed)
        out = dict(n=int(len(a)), displacement=float(np.median(off)), distance=float(np.median(np.linalg.norm(self.anat["verts"][a] - self.anat["verts"][b], axis=1))))
        for name, g in (("straight", None), ("geodesic", self.graph)):
            null = M.null_error(self.anat, self.key, a, b, cfg, rng, g)[0]
            full = np.isfinite(null).all(1)
            out[name] = M.rsi(error, null)
            out[name + "_share"] = float(full.mean())
            out[name + "_error"] = float(np.median(error[full])) if full.any() else None
            for code, label in M.PAIRS.items():
                out[f"{name}_{label}"] = M.rsi(error[pair == code], null[pair == code])
        return out


def conditions(mix_ref, mix_csd, mix_net):
    """name -> list of (kind, share of connections, pair mix, spread)"""
    def mixture(ordered, straight=0.5, mix=mix_ref, spread=S0):
        return [("ordered", ordered, mix, spread), ("straight", (1 - ordered) * straight, mix, 0), ("surface", (1 - ordered) * (1 - straight), mix, 0)]

    c = {f"calibration|{s}": [("ordered", 1.0, mix_ref, float(s))] for s in SPREAD}
    c["calibration|random"] = [("random", 1.0, mix_ref, 0)]
    c["change|baseline"] = mixture(ORDERED)
    c["change|redrawn"] = mixture(ORDERED)
    c["change|more ordered"] = mixture(ORDERED + STEP)
    c["change|fewer ordered"] = mixture(ORDERED - STEP)
    c["change|smaller displacement"] = mixture(ORDERED, spread=S0 - 1)
    c["change|larger displacement"] = mixture(ORDERED, spread=S0 + 1)
    c["change|chance: more straight"] = mixture(ORDERED, straight=0.75)
    c["change|chance: more surface"] = mixture(ORDERED, straight=0.25)
    c["change|chance: all straight"] = mixture(ORDERED, straight=1.0)
    c["change|chance: all surface"] = mixture(ORDERED, straight=0.0)
    c["change|pairs: CSD"] = mixture(ORDERED, mix=mix_csd)
    c["change|pairs: network"] = mixture(ORDERED, mix=mix_net)
    for share in (0.4, 0.8):  # all unordered connections by one or the other kind of proximity, at other shares of ordered connections
        c[f"swap|{share} straight"], c[f"swap|{share} surface"] = mixture(share, straight=1.0), mixture(share, straight=0.0)
    c["change|longer 40%"] = mixture(ORDERED)
    c["change|longer 40%, straight"] = mixture(ORDERED, straight=1.0)
    c["change|longer 40%, surface"] = mixture(ORDERED, straight=0.0)
    c["change|shorter"] = c["change|longer"] = mixture(ORDERED)  # drawn again with a preference for short or long connections (LENGTH)
    return c


# one random stream per condition
SEED_INDEX = {name: i for i, name in enumerate([f"calibration|{s}" for s in SPREAD] + ["calibration|random"] + [f"change|{x}" for x in (
    "baseline", "redrawn", "more ordered", "fewer ordered", "smaller displacement", "larger displacement", "chance: more straight", "chance: more surface",
    "pairs: CSD", "pairs: network", "chance: all straight", "chance: all surface", "shorter", "longer", "longer 40%", "longer 40%, straight", "longer 40%, surface")]
    + ["swap|0.4 straight", "swap|0.4 surface", "swap|0.8 straight", "swap|0.8 surface"])}
LENGTH = {"change|shorter": -0.25, "change|longer": 0.25, "change|longer 40%": 0.4, "change|longer 40%, straight": 0.4, "change|longer 40%, surface": 0.4}  # relative change of the median straight-line distance between the ends


def with_length(subject, tract, change, rng):
    """Resamples a tractogram, within the ordered and the chance connections, so that the median distance between its ends changes."""
    a, b = tract[0], tract[1]
    d = np.linalg.norm(subject.anat["verts"][a] - subject.anat["verts"][b], axis=1)
    target, low, high = np.median(d) * (1 + change), -5.0, 5.0
    order = np.argsort(d)
    for _ in range(40):  # weights exp(k * d / mean(d)); k by bisection on the weighted median
        k = (low + high) / 2
        w = np.exp(k * d / d.mean())
        c = np.cumsum(w[order])
        median = d[order][np.searchsorted(c, c[-1] / 2)]
        low, high = (k, high) if median < target else (low, k)
    pick = rng.choice(len(d), len(d), p=w / w.sum())
    return [x[pick] for x in tract]


def run(subjects):
    os.makedirs(OUT, exist_ok=True)
    plan = conditions(*mixes())
    for sid in subjects:
        path = os.path.join(OUT, f"{sid}.json")
        rows = json.load(open(path))["rows"] if os.path.exists(path) else {}
        if not set(plan) - set(rows):
            continue
        start, subject = time.time(), Subject(sid)
        for name, parts in plan.items():
            if name in rows:
                continue
            rng = np.random.default_rng([cfg.seed, SEED_INDEX[name], int(sid)])
            drawn = [subject.draw(rng, kind, int(round(share * N)), mix, spread) for kind, share, mix, spread in parts]
            if name in LENGTH and len(drawn[0][0]):
                drawn = [with_length(subject, x, LENGTH[name], rng) if len(x[0]) else x for x in drawn]
            rows[name] = subject.score([np.concatenate(x) for x in zip(*drawn)])
        with open(path + ".tmp", "w") as f:
            json.dump(dict(sid=sid, rows=rows), f)
        os.replace(path + ".tmp", path)
        print(sid, f"{time.time() - start:.0f}s", flush=True)


def signed_rank_p(values):
    """Two-sided Wilcoxon signed-rank p of every row (normal approximation)."""
    from scipy.stats import norm, rankdata

    n = values.shape[1]
    total = (rankdata(np.abs(values), axis=1) * (values > 0)).sum(1)
    return 2 * norm.sf(np.abs(total - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24))


def statistics(subjects):
    """Medians over subjects of every condition, and the paired change against the baseline with both nulls (two-sided Wilcoxon, Holm
    over the 32 tests: 16 contrasts, two nulls). `mm per 0.01`: slope of the calibration between the two conditions around a value."""
    import pandas as pd

    from retinopath import stats as S

    data = {sid: json.load(open(os.path.join(OUT, f"{sid}.json")))["rows"] for sid in subjects}
    names, rows, tests = list(next(iter(data.values()))), [], []
    table = lambda name, column: pd.Series({s: d[name].get(column) for s, d in data.items()}, dtype=float)  # noqa: E731
    for name in names:
        part, item = name.split("|")
        for null in ("straight", "geodesic"):
            value = table(name, null).dropna()
            r = S.paired_test(value, n_boot=10_000)
            rows.append(dict(part=part, item=item, null=null, n=r["n"], median=r["median"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], q1=value.quantile(0.25),
                             q3=value.quantile(0.75), displacement_mm=table(name, "displacement").median(), distance_mm=table(name, "distance").median(), scored_share=table(name, null + "_share").median(),
                             endpoint_error=table(name, null + "_error").median(), **{p: table(name, f"{null}_{p}").median() for p in ("V1-V2", "V2-V3", "V1-V3")}))
            if part == "change" and item != "baseline":
                r = S.paired_test(table(name, null), table("change|baseline", null), n_boot=10_000)
                tests.append(dict(part="contrast to baseline", item=item, null=null, **r))
    # the full swap: every unordered connection by surface distance minus every one by straight-line distance
    for share, high, low in ((0.4, "swap|0.4 surface", "swap|0.4 straight"), (0.6, "change|chance: all surface", "change|chance: all straight"), (0.8, "swap|0.8 surface", "swap|0.8 straight")):
        for null in ("straight", "geodesic"):
            swap = S.paired_test(table(high, null), table(low, null), n_boot=10_000)
            rows.append(dict(part="full swap", item=share, null=null, **{k: swap[k] for k in ("n", "median", "ci_lo", "ci_hi", "p")}))
    # how often the decision rule is met, and how often the straight-line null alone is significant, in bootstrap samples of the subjects
    swaps = {f"complete switch, {share}": (high, low) for share, high, low in ((0.4, "swap|0.4 surface", "swap|0.4 straight"), (0.6, "change|chance: all surface", "change|chance: all straight"), (0.8, "swap|0.8 surface", "swap|0.8 straight"))}
    pairs = {**{name.split("|")[1]: (name, "change|baseline") for name in names if name.startswith("change|") and name != "change|baseline"}, **swaps}
    generator = np.random.default_rng(cfg.seed)
    for item, (first, second) in pairs.items():
        change = np.stack([(table(first, null) - table(second, null)).to_numpy() for null in ("straight", "geodesic")])
        change = change[:, np.isfinite(change).all(0)]
        sample = generator.integers(change.shape[1], size=(2000, change.shape[1]))
        line, surface = change[0][sample], change[1][sample]
        middle = np.median(line, 1), np.median(surface, 1)
        met = (signed_rank_p(line) < 0.05) & (signed_rank_p(surface) < 0.05) & (np.sign(middle[0]) == np.sign(middle[1])) & (np.minimum(*np.abs(middle)) >= 0.02)
        rows.append(dict(part="rule", item=item, n=change.shape[1], rule_met=met.mean(), straight_line_alone=(signed_rank_p(line) < 0.05).mean()))
    # largest shift within each area pair without a change in the order of the connections
    for item in ("chance: all straight", "chance: all surface", "longer 40%"):
        for null in ("straight", "geodesic"):
            rows.append(dict(part="within pairs", item=item, null=null, **{p: (table(f"change|{item}", f"{null}_{p}") - table("change|baseline", f"{null}_{p}")).median() for p in ("V1-V2", "V2-V3", "V1-V3")}))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = S.correct(tests.p, "holm")
    out = pd.concat([pd.DataFrame(rows), tests])
    out.to_csv(os.path.join(os.environ.get("ANALYSES_OUT", HERE), "known_connections.csv"), index=False)


if __name__ == "__main__":
    test = [str(s) for s in json.load(open(U.SUBJECTS))["test"]]
    if sys.argv[1] == "run":
        run(test[int(sys.argv[2])::int(sys.argv[3])])
    else:
        statistics(test)