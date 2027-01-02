"""Noise of the HCP 7T and 3T scans of the same 40 people.

The noise is the residual of an order-6 SH fit at b = 1000 s/mm2, relative to the b = 0 signal (median over pure white
matter).

Input: the prepared scans. Output: noise_7t.csv.
Run: python analyses/noise_7t.py
"""

import numpy as np
import pandas as pd
from dipy.core.geometry import cart2sphere
from dipy.reconst.shm import real_sh_descoteaux

from common import load_settings, session, subject_list, write_results
from retinopath import pipeline


def noise(sid, scan):
    cfg = load_settings()
    dwi, bvals, bvecs, _ = pipeline.load_dwi(cfg, session(sid, scan))
    white = pipeline.load_anat(cfg, session(sid, scan))["pve"][0] > 0.95
    shell = np.abs(bvals - 1000) < 100
    signal = dwi[..., shell][white].astype(np.float32).T
    b0 = dwi[..., bvals < 100][white].astype(np.float32).mean(1)
    _, theta, phi = cart2sphere(*bvecs[shell].T)
    basis = real_sh_descoteaux(6, theta, phi, legacy=True)[0]
    residual = signal - basis @ (np.linalg.pinv(basis) @ signal)
    return np.median(np.sqrt((residual**2).sum(0) / (len(basis) - basis.shape[1])) / b0)


if __name__ == "__main__":
    subjects = sorted(subject_list("t7"))
    at_7t, at_3t = (np.array([noise(sid, scan) for sid in subjects]) for scan in ("7t", "3t"))
    summary = dict(n=len(subjects), median_7t=np.median(at_7t), median_3t=np.median(at_3t))
    summary |= dict(median_ratio=np.median(at_7t / at_3t), less_noise_at_7t=(at_7t < at_3t).sum())
    write_results(pd.DataFrame([summary]).round(4), "noise_7t.csv")
