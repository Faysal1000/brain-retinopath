"""Comparison of two tractograms at equal geometry, without surrogates.

The streamlines are grouped by area pair, straight-line distance, surface distance and eccentricity of the lower-area
end, and weighted so that both tractograms have the same distribution over the groups. The effect is the reduction in
median endpoint error, 1 - E_first / E_second. Variants also group by the distance to the area border or by the polar
angle, use finer groups, or measure the error in eccentricity or polar angle alone.

Input: the tractograms of separate_run.py and, for the synthetic connections, the main runs (RESULTS_ROOT).
Output: outputs/separate_run/equal_geometry/, one file per subject.
Run: python analyses/equal_geometry.py
"""

import numpy as np

from common import NETWORKS, SEPARATE, Subject, Tract
from common import load_ends, run_all, save_rows, scored_subjects, session, streamline_ends
from known_connections import CHANGED_LENGTH, SyntheticSubject, conditions, even_mixture
from retinopath import pipeline, track
from separate_run import fit_csd

STORE = SEPARATE / "equal_geometry"
# inner edges of the groups: distances in mm, eccentricity in deg
EDGES = dict(straight=[3, 5, 7, 9, 12, 15, 20], surface=[5, 8, 12, 16, 22, 30], eccentricity=[1.5, 2.5, 4.0])
RANGE = dict(straight=(0, 30), surface=(0, 40), eccentricity=(0.5, 7))
BORDER, ANGLE = [3, 6, 10], [30, 60]  # mm, deg
VARIANTS = ("base", "border", "angle")
SYNTHETIC = (
    "redrawn",
    "more ordered",
    "fewer ordered",
    "longer 40%",
    "longer 40%, straight",
    "longer 40%, surface",
    "chance: all straight",
    "chance: all surface",
)


def finer(name):
    """Edges with a new one in the middle of every group."""
    low, high = RANGE[name]
    full = np.array([low, *EDGES[name], high], float)
    return np.sort(np.concatenate([EDGES[name], (full[:-1] + full[1:]) / 2]))


def weighted_median(values, weights):
    order = np.argsort(values, axis=None)
    cumulative = np.cumsum(weights.ravel()[order])
    return values.ravel()[order][np.searchsorted(cumulative, cumulative[-1] / 2)]


def shared_weights(first, second):
    """Weights that give two sets of group labels one distribution, and the overlap of the two distributions."""
    size = int(max(first.max(initial=0), second.max(initial=0))) + 1
    a, b = np.bincount(first, minlength=size), np.bincount(second, minlength=size)
    common = np.minimum(a / max(a.sum(), 1), b / max(b.sum(), 1))
    return (common / np.maximum(a, 1))[first], (common / np.maximum(b, 1))[second], common.sum()


def reduction(first, second, groups="base", quantity=0):
    """Reduction in the median error, and the overlap; `quantity` is 0 for position, 1 eccentricity, 2 polar angle."""
    if len(first.a) < 100 or len(second.a) < 100:
        return np.nan, np.nan
    u, v, overlap = shared_weights(first.groups[groups], second.groups[groups])
    return 1 - weighted_median(first.errors[quantity], u) / weighted_median(second.errors[quantity], v), overlap


def grouped(subject, *ends, key=None):
    """Tract with the group labels of every variant in `groups`."""
    tract = Tract(subject, *ends, key=key)
    verts, graph, higher = subject.anat["verts"], subject.graph, tract.pair % 10
    vertices, place = np.unique(tract.a, return_inverse=True)
    table = graph.table(vertices, graph.roi) if len(vertices) else np.zeros((0, len(graph.roi)))
    surface = table[place, graph.pos[tract.b]]
    straight = np.linalg.norm(verts[tract.a] - verts[tract.b], axis=1)
    eccentricity, border = tract.key["ecc"][tract.a], np.zeros(len(tract.a))
    for area in (2, 3):
        chosen = higher == area
        border[chosen] = table[:, subject.anat["area"][graph.roi] == area].min(1)[place][chosen]
    angle = np.degrees(np.arcsin(np.abs(np.sin(np.radians(tract.key["ang"][tract.a])))))  # from the horizontal meridian

    def labels(straight_edges, surface_edges, eccentricity_edges):
        out = np.searchsorted([12, 13, 23], tract.pair)
        for values, edges in ((straight, straight_edges), (surface, surface_edges), (eccentricity, eccentricity_edges)):
            out = out * (len(edges) + 1) + np.digitize(values, edges)
        return out

    base = labels(*EDGES.values())
    tract.groups = {
        "base": base,
        "border": base * (len(BORDER) + 1) + np.digitize(border, BORDER),
        "angle": base * (len(ANGLE) + 1) + np.digitize(angle, ANGLE),
        "finer_eccentricity": labels(EDGES["straight"], EDGES["surface"], finer("eccentricity")),
        "finer_all": labels(*(finer(name) for name in EDGES)),
    }
    return tract


def effects(first, second, groups=VARIANTS):
    out = {}
    for name in groups:
        out[name], out[f"{name}_overlap"] = reduction(first, second, name)
    return out


def compare_methods(subject, ends):
    """Every method against the order-limited and the super-resolved CSD."""
    for threshold in ("0.7", "0.1"):
        for protocol in ("D12", "P3", "P2", "P1"):
            start, end = f"{protocol}|", f"|{threshold}|a"
            methods = sorted(name.split("|")[1] for name in ends if name.startswith(start) and name.endswith(end))
            tracts = {m: grouped(subject, *streamline_ends(ends, f"{protocol}|{m}|{threshold}")) for m in methods}
            labels = dict(threshold=threshold, protocol=protocol)
            for method in methods:
                for other in ("csd", "csd8"):
                    if method in ("csd", other) or other not in tracts:
                        continue
                    first, second = tracts[method], tracts[other]
                    row = dict(part="methods", first=method, second=other) | labels | effects(first, second, ("base",))
                    if method == "csd8" or method in NETWORKS:
                        row |= effects(first, second)
                        row["eccentricity_error"] = reduction(first, second, quantity=1)[0]
                        row["angle_error"] = reduction(first, second, quantity=2)[0]
                        row |= effects(first, second, ("finer_eccentricity", "finer_all"))
                    yield row
            if threshold == "0.7" and protocol != "P1":
                again = grouped(subject, *tracked_again(subject, protocol))
                yield dict(part="retrack", first="csd, tracked again", second="csd") | labels | effects(
                    again, tracts["csd"]
                )


def tracked_again(subject, protocol):
    """Ends of CSD on one protocol, tracked with another random stream."""
    cfg, anat = subject.cfg, subject.anat
    data = pipeline.protocol(cfg, session(subject.sid), protocol, anat)
    sh = pipeline.on_ref_grid(dict(sh=fit_csd(cfg, data, "csd")), anat)
    seeds, _ = track.make_seeds(anat, cfg, cfg.seed)
    lines = track.run_tracking(sh, anat["affine"], anat["pve"], seeds, cfg, cfg.seed + 77, 1, "pft")
    ends = track.endpoints(lines, anat, cfg)
    lower, higher, pair, keep = track.area_pairs(ends, anat)
    return lower, higher, pair, ends["length"][keep]


def compare_synthetic(subject):
    """Known changes of the synthetic connections, in two random draws; `draw` 1 has only the basic groups."""
    plan = conditions()
    changes = {name: (plan[f"change|{name}"], CHANGED_LENGTH.get(name, 0)) for name in ("baseline", *SYNTHETIC)}
    straight, surface, even = plan["swap|0.4 straight"], plan["swap|0.4 surface"], even_mixture()
    switches = {
        "60% ordered, straight": plan["change|chance: all straight"],
        "60% ordered, surface": plan["change|chance: all surface"],
        "40% ordered, straight": straight,
        "40% ordered, surface": surface,
        "40% ordered": even,
    }
    second = changes | {
        "40% ordered": (even, 0),
        "40% ordered, 60% longer": (even, 0.6),
        "40% ordered, surface": (surface, 0),
        "40% ordered, straight": (straight, 0),
        "40% ordered, 60% longer, surface": (surface, 0.6),
        "40% ordered, 60% longer, straight": (straight, 0.6),
    }
    draw = lambda seed, parts, change=0: grouped(subject, *subject.draw(seed, parts, change)[:3])
    seeds = {name.split("|")[1]: index for index, name in enumerate(plan)}
    first = {name: draw(seeds[name], *condition) for name, condition in changes.items()}
    first |= {name: draw(500 + number, parts) for number, (name, parts) in enumerate(switches.items())}
    second = {name: draw(700 + number, *condition) for number, (name, condition) in enumerate(second.items())}
    pairs = [(name, "baseline") for name in SYNTHETIC]
    pairs += [(f"40% ordered, {kind}", "40% ordered") for kind in ("straight", "surface")]
    pairs += [("40% ordered, surface", "40% ordered, straight")]
    for number, tracts, compared, groups in (
        (1, first, pairs + [("60% ordered, surface", "60% ordered, straight")], ("base",)),
        (2, second, pairs + [(name, "40% ordered") for name in second if "60% longer" in name], VARIANTS),
    ):
        for a, b in compared:
            row = dict(part="synthetic", draw=number, first=a, second=b)
            yield row | effects(tracts[a], tracts[b], groups)


def run(sid):
    path = STORE / f"{sid}.csv"
    if not path.exists():
        rows = [*compare_methods(Subject(sid), load_ends("main", sid)), *compare_synthetic(SyntheticSubject(sid))]
        save_rows(rows, path, sid)


if __name__ == "__main__":
    run_all(run, scored_subjects())
