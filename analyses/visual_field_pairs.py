"""Visual-field positions at the two ends of the streamlines, for the reference, its surrogates and D12.

Input: tractograms and scores of the separate run. Output: visual_field_pairs.npz (group means).
Run: python analyses/visual_field_pairs.py
"""

from unittest.mock import patch

import numpy as np

from common import RESULTS, Subject, Tract, load_ends, run_all, scored_subjects, streamline_ends
from retinopath import metrics

METHODS = {
    "reference": "REF|msmt_csd|0.7",
    "csd": "D12|csd|0.7",
    "csd8": "D12|csd8|0.7",
    "path": "D12|net100_path_s0|0.7",
}
ECC, ANG = np.exp(np.linspace(np.log(0.5), np.log(7), 19)), np.linspace(-90, 90, 19)  # edges (deg)
RATIO, DEGREES = 1.5, 15  # limits of a match in eccentricity and in polar angle


def run(sid):
    subject, ends, counts, share = Subject(sid), load_ends("main", sid), {}, {}
    ecc, radians = subject.key["ecc"], np.radians(subject.key["ang"])
    angle = np.degrees(np.arctan2(np.sin(radians), np.abs(np.cos(radians))))  # from the horizontal, hemifields folded

    def add(name, a, ecc_b, angle_b):
        pairs = ((ecc[a], ecc_b, ECC), (angle[a], angle_b, ANG))
        counts[name] = np.stack([np.histogram2d(x, y, [edges, edges])[0] for x, y, edges in pairs])
        same_ecc = np.abs(np.log(ecc[a] / ecc_b)) < np.log(RATIO)
        share[name] = [same_ecc.mean(), np.mean(np.abs(angle[a] - angle_b) < DEGREES)]

    # null_error then returns the positions of the surrogate ends instead of their errors
    positions = lambda key, lower, higher: (ecc[higher], angle[higher], angle[higher])
    for name, job in METHODS.items():
        tract = Tract(subject, *streamline_ends(ends, job))
        add(name, tract.a, ecc[tract.b], angle[tract.b])
        for null, graph in (("straight", None), ("surface", subject.graph)) if name == "reference" else ():
            rng = np.random.default_rng(subject.cfg.seed)
            with patch.object(metrics, "endpoint_error", positions):
                data = subject.anat, subject.key, tract.a, tract.b, subject.cfg, rng, graph
                ecc_b, angle_b, _ = metrics.null_error(*data)
            full = np.isfinite(ecc_b).all(1)
            add(null, np.repeat(tract.a[full], ecc_b.shape[1]), ecc_b[full].ravel(), angle_b[full].ravel())
    return counts, share


if __name__ == "__main__":
    results, out = run_all(run, scored_subjects(), workers=5), dict(ecc=ECC, ang=ANG)
    for name in results[0][0]:
        counts = np.stack([counts[name] for counts, _ in results])
        density = (counts / counts.sum((2, 3), keepdims=True)).mean(0)  # mean over subjects
        out[name] = density / density.sum(2, keepdims=True)  # each position of the lower-area end sums to 1
        out[f"share_{name}"] = np.median([share[name] for _, share in results], 0)
    np.savez_compressed(RESULTS / "visual_field_pairs.npz", **out)
