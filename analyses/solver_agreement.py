"""Agreement of the batched MSMT-CSD solver with DIPY's on random white-matter voxels of full HCP scans.

Input: the prepared scans. Output: solver_agreement.csv.
Run: python analyses/solver_agreement.py SID [SID ...]
"""

import sys

import numpy as np
import pandas as pd

from common import load_settings, run_all, session, write_results
from retinopath import pipeline
from retinopath.recon import fit_msmt

N_VOXELS, SEED = 500, 2026


def compare(sid):
    scan = pipeline.protocol(load_settings(), session(sid), "REF")
    white = scan["pve"][0] > 0.5
    mask = np.zeros(white.shape, bool)
    mask.flat[np.random.default_rng(SEED).choice(np.flatnonzero(white), N_VOXELS, replace=False)] = True
    batched, dipy = (fit_msmt(scan, mask, use_dipy=flag)[:, mask].T.astype(float) for flag in (False, True))
    a, b = batched[:, 1:], dipy[:, 1:]
    acc = (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))
    difference = np.linalg.norm(batched - dipy, axis=1) / np.linalg.norm(dipy, axis=1)
    return dict(
        sid=sid,
        voxels=len(acc),
        acc_median=np.median(acc),
        acc_p1=np.percentile(acc, 1),
        acc_min=acc.min(),
        voxels_below_0_95=int((acc < 0.95).sum()),
        relative_difference_median=np.median(difference),
    )


if __name__ == "__main__":
    write_results(pd.DataFrame(run_all(compare, sys.argv[1:], workers=4)), "solver_agreement.csv")
