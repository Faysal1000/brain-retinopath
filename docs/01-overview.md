# Overview

V1, V2 and V3 each hold a map of the visual field, and short fibers between them join points that represent the same
location. The benchmark tracks V1 to V3 connections in low-quality diffusion MRI and scores each streamline against
the subject's own 7T retinotopy. Retinotopy is used only for scoring, never as network input or target.

## Pipeline

```mermaid
flowchart TD
    CROP[HCP 3T scan<br/>crop around V1 to V3] --> REF[Reference fODF]
    CROP --> DEG[Low-quality protocols]
    DEG --> CLS[Classical fODFs]
    DEG --> NET[Network fODFs]
    REF --> TRK[Tractography<br/>same seeds and settings]
    CLS --> TRK
    NET --> TRK
    TRK --> RSI[Retinotopic specificity index]
    PRF[pRF maps] --> RSI
    RSI --> ST[Paired tests over subjects]
```

## Data

- **Test:** 164 HCP subjects with 7T retinotopy. The index can be computed for 163.
- **Training and validation:** 12, 35 or 100 HCP subjects without retinotopy for training, 8 for validation.
- **Acquired scans:** HCP 7T of 40 test subjects and 8 subjects of the Natural Scenes Dataset.
- **Reproducibility:** 20 HCP Retest subjects.

## Protocols

| Name | Changes | Role |
|---|---|---|
| REF | Full scan | Reference |
| P1, P2, P3 | Fewer directions and larger voxels, P3 also noise | Core protocols, from research to clinical grade |
| D64, D32, D12 | Directions | Sweep |
| V20, V25 | Voxel size | Sweep |
| N30, N15, N10, N7 | Noise added to P2 | Sweep |

D64, D32 and D12 are subsets of the measured volumes. Larger voxels and noise are simulated.

## Methods

- **Classical:** CSD, CSD of higher harmonic orders, RUMBA-SD, CSD after MP-PCA denoising or interpolation, and
  probabilistic tracking of CSD. The higher orders are computed by scripts in [analyses/](../analyses/README.md).
- **Networks:** FODRefine with a voxel loss (`voxel`) or an added path loss (`path`), FOD-Net, a signal U-Net and a
  voxel-wise MLP. Two ablations of FODRefine: one-step loss and no anatomy.

## Score

The endpoint error of a streamline is the visual-field distance between the pRF centers of its two ends. The
retinotopic specificity index is `RSI = 1 - median(error) / median(surrogate error)`. Surrogates keep one end and move
the other within its area at the same distance, measured straight or along the cortical surface. A difference is
**established** when it is significant, has the same sign and is at least 0.02 with both distances.
Details are in [07-scoring.md](07-scoring.md).

## Hypotheses

| | Statement |
|---|---|
| H1 | Reference tractography is more retinotopic than cortical proximity predicts |
| H2 | A network recovers a larger share of the lost voxel-wise accuracy than of the lost RSI |
| H3 | The path loss raises the RSI over the voxel loss without lower voxel-wise accuracy |
| H4 | The gain of a network over CSD grows with the severity of the degradation |
