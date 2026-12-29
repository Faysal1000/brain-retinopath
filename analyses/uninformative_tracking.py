"""What do the two nulls of the RSI give to tractograms without directional information?

Fiber directions that carry no information are tracked in every test subject with the seeds, tracker, tissue maps, endpoint
assignment and scoring of the paper. The tractograms are scored with both nulls (surrogates matched by straight-line distance or by
distance along the white surface).

Tracked fODFs, five realizations each, pooled within a subject before scoring:
  random         one lobe per white-matter voxel in an independent, uniformly random direction
  noprior        no preferred direction (isotropic; a 2% order-2 term only gives each streamline a starting direction)
  normal         lobe along the inward surface normal within 5 mm of the white surface, no preferred direction elsewhere
  smooth         the lobes of `random`, in random directions that vary smoothly in space
Not tracked:
  near_straight  the proximity-only bound: each seed vertex joined to a vertex of another area, p ~ exp(-straight-line distance / 5 mm)
  near_surface   the same with the distance along the white surface

No diffusion data are needed: six small files per subject (white and pial surfaces, FreeSurfer segmentation, brain mask for the
image grid; about 3.5 MB) and the pRF results.

Usage:  python uninformative_tracking.py download | run SHARD N_SHARDS
RETINO_CONFIG: config file (default: config.yaml of the repository). RETINO_SUBJECTS: subjects.json with the test list.
TRACKING_OUT: folder of the per-subject results. The statistics are made by uninformative_tracking_stats.py.
"""
import json
import os
import shutil
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("RETINO_REPO", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from retinopath.core import load_config  # noqa: E402

cfg = load_config(False, os.environ.get("RETINO_CONFIG"))
OUT = os.environ.get("TRACKING_OUT", os.path.join(HERE, "uninformative_tracking"))
SUBJECTS = os.environ.get("RETINO_SUBJECTS", os.path.join(REPO, "outputs", "subjects.json"))
TRACKED, REALIZATIONS = ("random", "noprior", "normal", "smooth"), 5
SMOOTHING = 3.0  # SD (voxels of 1.25 mm) of the Gaussian that smooths the random directions
BINS = ((0, 5), (5, 10), (10, 15), (15, 40))  # straight-line distance between the two ends (mm)
FEWER = 5  # surrogates in the check with fewer surrogates per streamline


def files(sid):
    base = f"HCP_1200/{sid}/T1w/"
    return [base + "aparc+aseg.nii.gz", base + "Diffusion/nodif_brain_mask.nii.gz"] + [
        f"{base}fsaverage_LR32k/{sid}.{h}.{s}_MSMAll.32k_fs_LR.surf.gii" for h in "LR" for s in ("white", "pial")]


def download(subjects):
    from concurrent.futures import ThreadPoolExecutor

    from retinopath.download import HCP_BUCKET, hcp_client, s3_get

    s3 = hcp_client(cfg)
    jobs = [key for sid in subjects for key in files(sid)]
    with ThreadPoolExecutor(24) as pool:
        sizes = list(pool.map(lambda key: s3_get(s3, HCP_BUCKET, key, cfg.P.hcp / key)[1], jobs))
    print(f"{len(jobs)} files, {sum(sizes) / 1e9:.2f} GB")


def anatomy(sid):
    from retinopath.subject import build_anat, subject_dir

    folder = subject_dir(cfg, sid)
    grid = folder / "Grid"  # build_anat reads only the grid of the diffusion image; the brain mask has the same grid
    grid.mkdir(exist_ok=True)
    if not (grid / "data.nii.gz").exists():
        shutil.copy(folder / "Diffusion" / "nodif_brain_mask.nii.gz", grid / "data.nii.gz")
    return build_anat(cfg, sid, dwi_kind="Grid")


def lobe(directions, orders=8, smoothing=0.01):
    """SH coefficients (n, 45) of a symmetric lobe along each unit vector."""
    from retinopath.recon import sh_matrix

    degree = np.concatenate([[l] * (2 * l + 1) for l in range(0, 9, 2)])
    weights = np.where(degree <= orders, np.exp(-smoothing * degree * (degree + 1)), 0)
    return sh_matrix(directions, 8) * weights


def field(kind, anat, rng):
    mask = anat["pve"][0] > cfg.wm_mask_thr
    sh = np.zeros((45,) + mask.shape, np.float32)
    if kind == "smooth":
        u = np.stack([gaussian_filter(rng.normal(size=mask.shape), SMOOTHING)[mask] for _ in range(3)], 1)
    else:
        u = rng.normal(size=(int(mask.sum()), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if kind in ("random", "smooth"):
        sh[:, mask] = lobe(u).T
        return sh
    flat = 0.02 * lobe(u, orders=2)
    flat[:, 0] = 1 / (2 * np.sqrt(np.pi))
    sh[:, mask] = flat.T
    if kind == "normal":
        near = mask & (np.linalg.norm(anat["normal_field"], axis=0) > 0.5)
        sh[:, near] = lobe(anat["normal_field"][:, near].T).T
    return sh


def tracked(kind, anat, seeds, sid):
    """V1-V3 streamlines of all realizations: lower-area end, higher-area end, pair code, length (mm)."""
    from retinopath.track import area_pairs, endpoints, run_tracking

    index, parts = TRACKED.index(kind), []
    for r in range(REALIZATIONS):
        sh = field(kind, anat, np.random.default_rng([cfg.seed, index, r, int(sid)]))
        lines = run_tracking(sh, anat["affine"], anat["pve"], seeds, cfg, cfg.seed + 100 * r + 1000 * index, 1, "pft")
        ends = endpoints(lines, anat, cfg)
        lower, higher, pair, keep = area_pairs(ends, anat)
        parts.append((lower, higher, pair, ends["length"][keep]))
    return [np.concatenate(x) for x in zip(*parts)]


def near_surface(anat, graph, scale=5.0, reach=30.0):
    """The proximity-only bound with partners drawn by the distance along the surface."""
    rng = np.random.default_rng(cfg.seed)
    roi = graph.roi
    distance = graph.table(roi, roi)
    allowed = (anat["area"][roi][:, None] != anat["area"][roi]) & (anat["hemi"][roi][:, None] == anat["hemi"][roi]) & (distance <= reach)
    first, second = [], []
    for row, vertex in enumerate(roi):
        candidates = np.flatnonzero(allowed[row])
        if len(candidates):
            weights = np.exp(-distance[row, candidates] / scale)
            first += [vertex] * cfg.seeds_per_vertex
            second += list(roi[rng.choice(candidates, cfg.seeds_per_vertex, p=weights / weights.sum())])
    first, second = np.array(first, int), np.array(second, int)
    swap = anat["area"][first] > anat["area"][second]
    lower, higher = np.where(swap, second, first), np.where(swap, first, second)
    return lower, higher, anat["area"][lower] * 10 + anat["area"][higher], np.linalg.norm(anat["verts"][lower] - anat["verts"][higher], axis=1)


def score(anat, key, graph, lower, higher, pair, length):
    """For each null and subset: number of scored streamlines, median endpoint error and median surrogate error (deg)."""
    from retinopath import metrics as M

    valid = key["valid"][lower] & key["valid"][higher]
    out = dict(n_pairs=int(len(lower)), n_valid=int(valid.sum()), cells={})
    if not valid.any():
        return out
    a, b, pair, length = lower[valid], higher[valid], pair[valid], length[valid]
    error = M.endpoint_error(key, a, b)[0]
    distance = np.linalg.norm(anat["verts"][a] - anat["verts"][b], axis=1)
    out["length_valid"] = float(np.median(length))
    for surrogates in (cfg.n_null, FEWER):
        settings = cfg.__class__({**cfg, "n_null": surrogates})
        rng = np.random.default_rng(cfg.seed)  # one generator for both nulls, straight-line first, as in metrics.retinotopic_scores
        null = {name: M.null_error(anat, key, a, b, settings, rng, g)[0] for name, g in (("straight", None), ("geodesic", graph))}
        full = {name: np.isfinite(x).all(1) for name, x in null.items()}
        both = full["straight"] & full["geodesic"]
        tag = "" if surrogates == cfg.n_null else f"_k{surrogates}"
        for name, x in null.items():
            subsets = {"all": full[name]}
            if not tag:
                subsets.update({"both": both, **{M.PAIRS[code]: full[name] & (pair == code) for code in M.PAIRS}})
                subsets.update({f"{low}-{high}": full[name] & (distance >= low) & (distance < high) for low, high in BINS})
            for subset, chosen in subsets.items():
                n = int(chosen.sum())
                out["cells"][f"{name}{tag}|{subset}"] = [n, float(np.median(error[chosen])), float(np.median(x[chosen]))] if n else [0, None, None]
    return out


def run(subjects):
    from retinopath import metrics as M
    from retinopath.pipeline import proximity_tract
    from retinopath.track import make_seeds

    os.makedirs(OUT, exist_ok=True)
    for sid in subjects:
        path = os.path.join(OUT, f"{sid}.json")
        if os.path.exists(path):
            continue
        start = time.time()
        anat = anatomy(sid)
        graph, key = M.Geodesic(anat), M.get_key(anat, cfg)
        seeds, _ = make_seeds(anat, cfg, cfg.seed)
        rows = []
        for kind in TRACKED + ("near_straight", "near_surface"):
            if kind in TRACKED:
                tract = tracked(kind, anat, seeds, sid)
            elif kind == "near_straight":
                bound = proximity_tract(anat, cfg)
                tract = [bound["a"], bound["b"], bound["pair"], bound["length"]]
            else:
                tract = near_surface(anat, graph)
            rows.append(dict(sid=sid, control=kind, **score(anat, key, graph, *tract)))
        with open(path + ".tmp", "w") as f:
            json.dump(rows, f)
        os.replace(path + ".tmp", path)
        print(sid, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    test = [str(s) for s in json.load(open(SUBJECTS))["test"]]
    if sys.argv[1] == "download":
        download(test)
    else:
        run(test[int(sys.argv[2])::int(sys.argv[3])])
