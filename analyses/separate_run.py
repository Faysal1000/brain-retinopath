"""Separate tracking run: CSD of several orders and all networks, tracked in one go on the scans that the main code prepared.

Input: the prepared scans in data/cache (notebook 02) and the trained networks in outputs_train12, outputs_train35 and
outputs_train100. Output: outputs/separate_run/tracts/<run>/, one file per subject with the streamline ends of every
tractogram (`protocol|method|threshold|name`) and the ACC of every fODF.
Run: python analyses/separate_run.py <run>, where <run> is one of RUNS
"""

import json
import sys
from functools import cache

import numpy as np
import torch

from common import NETWORKS, REPO, SEPARATE, load_settings, session, subject_list
from retinopath import metrics, model, pipeline, recon, track
from retinopath.core import atomic, get_device
from retinopath.degrade import make_protocol, select_volumes, to_grid
from retinopath.train import predict

REFINE = [f"net{size}_{name}_s{seed}" for size in (12, 35, 100) for name in ("path", "voxel") for seed in (0, 1, 2)]
SMALL_SIGNAL = ["net12_signal_s0", "net12_mlp_s0"]
LATE = ["net100_fodnet_s0", "net100_signal_s0", "net100_mlp_s0"]
CORE_METHODS = ["csd", "csd8", *REFINE, *LATE, *SMALL_SIGNAL]
SETTINGS = ("0.3_0.1", "3_0.1", "1_0.05", "1_0.2")  # weight and threshold of the non-negativity constraint of CSD
FITS = [f"csd{order}_{setting}" for order in (6, 8) for setting in SETTINGS]
ALL_ORDERS = ["csd", "csd4", "csd6", "csd8", *NETWORKS]
SWEEP = {protocol: ["csd", "csd8"] for protocol in ("N30", "N15", "N10", "N7")}

# run: (scan, {protocol: methods}, sampling thresholds)
RUNS = {
    "main": (
        "3t",
        {
            "REF": ["msmt_csd"],
            "P1": [method for method in CORE_METHODS if method != "csd8"],  # csd already has order 8
            "P2": CORE_METHODS,
            "P3": CORE_METHODS,
            "D12": ["csd", "csd8", *REFINE, *LATE],
            "D32": ["csd", "csd8"],
        },
        (0.7, 0.1),
    ),
    "noise": ("3t", SWEEP, (0.7,)),
    "threshold": ("3t", {protocol: ["csd", "csd8", "net100_path_s0"] for protocol in ("P3", "D12")}, (0.4,)),
    "order4_3t": ("3t", {"D12": ["csd4"]}, (0.7, 0.1)),
    "order6_3t": ("3t", {"D12": ["csd6"]}, (0.7, 0.1)),
    "order6_3t_P2": ("3t", {"P2": ["csd6"]}, (0.7, 0.1)),
    "order6_3t_P3": ("3t", {"P3": ["csd6"]}, (0.7, 0.1)),
    "7t": (
        "7t",
        {"NATIVE": ["csd", *NETWORKS]} | {protocol: ["csd", "csd8", *NETWORKS] for protocol in ("D32", "D12")},
        (0.7, 0.1),
    ),
    "order4_7t": ("7t", {"D12": ["csd4"]}, (0.7, 0.1)),
    "order6_7t": ("7t", {"D12": ["csd6"]}, (0.7, 0.1)),
    "order6_7t_D32": ("7t", {"D32": ["csd6"]}, (0.7, 0.1)),
    # in the 40 subjects with 7T scans
    "second_set": ("3t", {"SECOND_SET": ALL_ORDERS}, (0.7,)),
    "csd_settings_3t": ("3t", {"D12": FITS, "P3": FITS}, (0.7,)),
    "csd_settings_7t": ("7t", {"D12": FITS}, (0.7,)),
}


def simulate(cfg, scan, name):
    """The scan of a protocol; SECOND_SET has 12 directions that D12 does not use."""
    if name != "SECOND_SET":
        return pipeline.protocol(cfg, scan, name)
    anat, (dwi, bvals, bvecs, _), spec = (
        pipeline.load_anat(cfg, scan),
        pipeline.load_dwi(cfg, scan),
        cfg.protocols["D12"],
    )
    kept = np.setdiff1d(np.arange(len(bvals)), select_volumes(bvals, bvecs, spec["shells"], n_b0=0))
    return make_protocol(dwi[..., kept], bvals[kept], bvecs[kept], anat["affine"], anat["pve"], spec, cfg.n_b0)


def fit_csd(cfg, data, method, several_shells=False):
    """SH coefficients of CSD with the order that the directions allow (csd) or another one (csd<order>).

    csd<order>_<weight>_<threshold> also changes the non-negativity constraint.
    """
    mask, (order, *setting) = data["pve"][0] > cfg.wm_mask_thr, method[3:].split("_")
    if several_shells:
        sh = recon.fit_msmt(data, mask, 1)
    else:
        options = dict(zip(("lambda_", "tau"), map(float, setting)), order=int(order) if order else None)
        sh = recon.fit_csd(data, mask, 1, **options)
    return recon.pad_order(sh, cfg.sh_order_out).astype(np.float16).astype(np.float32)


@cache
def load_network(method):
    size, variant, seed = method[3:].split("_")
    cfg = load_settings()
    network = model.build_model(cfg, model.apply_variant(cfg, variant))
    path = REPO / f"outputs_train{size}/models/{variant}_{seed}/best.pt"
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    if hasattr(network, "tile"):
        network.tile = 24  # FOD-Net in smaller blocks needs less memory
    return network.to(get_device()).eval(), cfg


def apply_network(method, data, csd, anat):
    """fODF of a network on the crop grid, from the CSD fODF or from the signal."""
    network, cfg = load_network(method)
    if cfg.model.input == "fodf":
        inputs = csd
    else:
        signal = recon.signal_sh(data["dwi"], data["bvals"], data["bvecs"], cfg.shells_in, cfg.sh_order_in)
        inputs = np.moveaxis(to_grid(np.moveaxis(signal, 0, -1), anat["shape"]), -1, 0)
    sh = predict(cfg, network, inputs.astype(np.float16), pipeline.anat_channels(anat), get_device())
    return (sh * (anat["pve"][0] > cfg.wm_mask_thr)).astype(np.float16).astype(np.float32)


def fodfs(cfg, scan, anat, name, methods):
    """Yields (method, fODF on the crop grid) for one protocol."""
    if name == "REF":
        yield "msmt_csd", pipeline.on_ref_grid(pipeline.fodf(cfg, scan, "REF", "msmt_csd"), anat)
        return
    data, csd = simulate(cfg, scan, name), None
    for method in methods:
        if method.startswith("net"):
            sh = apply_network(method, data, csd, anat)
        else:
            sh = pipeline.on_ref_grid(dict(sh=fit_csd(cfg, data, method, name == "NATIVE")), anat)
        csd = sh if method == "csd" else csd
        yield method, sh


def track_ends(cfg, anat, sh, threshold):
    """Ends, area pair and length of the V1-V3 streamlines, and the numbers of seeds and streamlines."""
    cfg.tracking["pmf_threshold"] = threshold
    seeds, _ = track.make_seeds(anat, cfg, cfg.seed)
    lines = track.run_tracking(sh, anat["affine"], anat["pve"], seeds, cfg, cfg.seed, 1, "pft")
    ends = track.endpoints(lines, anat, cfg)
    lower, higher, pair, keep = track.area_pairs(ends, anat)
    out = dict(a=lower.astype(np.int32), b=higher.astype(np.int32), pair=pair.astype(np.int8))
    return out | dict(length=ends["length"][keep].astype(np.float32), count=np.array([len(seeds), len(lines)]))


def process(cfg, job):
    run, sid = job
    path = SEPARATE / f"tracts/{run}/{sid}.npz"
    if path.exists():
        return
    kind, plan, thresholds = RUNS[run]
    scan, out, accuracy = session(sid, kind), {}, {}
    anat = pipeline.load_anat(cfg, scan)
    reference = pipeline.on_ref_grid(pipeline.fodf(cfg, scan, "REF", "msmt_csd"), anat) if kind == "3t" else None
    for name, methods in plan.items():
        label = "D12" if name == "SECOND_SET" else name
        for method, sh in fodfs(cfg, scan, anat, name, methods):
            if reference is not None and name != "REF":
                values = metrics.voxel_metrics(sh, reference, anat["pve"][0] > 0.5)
                accuracy[f"{label}|{method}"] = [float(value) for value in values]  # ACC and peak angle
            for threshold in thresholds:
                ends = track_ends(cfg, anat, sh, threshold)
                out |= {f"{label}|{method}|{threshold}|{key}": value for key, value in ends.items()}
    out["accuracy"] = np.array(json.dumps(accuracy))
    atomic(path, lambda temporary: np.savez_compressed(open(temporary, "wb"), **out))


if __name__ == "__main__":
    name = sys.argv[1]
    few = RUNS[name][0] == "7t" or name in ("second_set", "csd_settings_3t")
    jobs = [(name, sid) for sid in subject_list("t7" if few else "test")]
    pipeline.each(load_settings(), process, jobs, name, gb=6)
