"""Agreement of the batched MSMT-CSD solver with DIPY's voxel-wise solver (Appendix B of the paper).

Random white-matter voxels (white-matter fraction > 0.5) of the full HCP scan of a few subjects outside the test list are fitted with
both solvers (retinopath.recon.fit_msmt, same model and responses). Per subject: median, 1st percentile and minimum of the angular
correlation (orders l > 0) and the relative difference of the coefficients.
Output: solver_agreement.csv. Usage: python solver_agreement.py SID [SID ...]   (the crops are prepared, and downloaded, if missing)
CACHE: folder with the crops of these subjects (default: the cache folder of config.yaml).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("RETINO_REPO", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
N_VOXELS, SEED = 500, 2026


def compare(sid):
    from retinopath import pipeline as PL
    from retinopath.core import load_config
    from retinopath.recon import fit_msmt

    cfg = load_config(False, os.environ.get("RETINO_CONFIG"))
    if os.environ.get("CACHE"):
        cfg.P["cache"] = Path(os.environ["CACHE"])
    session = PL.session(sid)
    PL.prepare(cfg, session)
    anat = PL.load_anat(cfg, session)
    scan = PL.protocol(cfg, session, "REF", anat)
    white = scan["pve"][0] > 0.5
    chosen = np.random.default_rng(SEED).choice(np.flatnonzero(white), N_VOXELS, replace=False)
    mask = np.zeros(white.size, bool)
    mask[chosen] = True
    mask = mask.reshape(white.shape)
    batched, dipy = (fit_msmt(scan, mask, use_dipy=flag)[:, mask].T.astype(float) for flag in (False, True))
    a, b = batched[:, 1:], dipy[:, 1:]
    acc = (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))
    difference = np.linalg.norm(batched - dipy, axis=1) / np.linalg.norm(dipy, axis=1)
    return dict(sid=sid, voxels=len(acc), acc_median=np.median(acc), acc_p1=np.percentile(acc, 1), acc_min=acc.min(),
                voxels_below_0_95=int((acc < 0.95).sum()), relative_difference_median=np.median(difference))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        out = pd.DataFrame(pool.map(compare, sys.argv[1:]))
    out.to_csv(os.path.join(os.environ.get("ANALYSES_OUT", HERE), "solver_agreement.csv"), index=False)
    print(out.round(4).to_string(index=False))
