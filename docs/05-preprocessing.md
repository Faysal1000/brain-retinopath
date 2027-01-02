# Preprocessing and fODF reconstruction

Code: [subject.py](../src/retinopath/subject.py), [nsd.py](../src/retinopath/nsd.py),
[degrade.py](../src/retinopath/degrade.py), [recon.py](../src/retinopath/recon.py) and
[atlas.py](../src/retinopath/atlas.py), called from [pipeline.py](../src/retinopath/pipeline.py).

## Sessions

A session is one scan of one subject, cached in `data/cache/<tag>/`.

| `kind` | Data | Tag |
|---|---|---|
| `3T` | HCP 1200 release, 3T | `<sid>` |
| `7T` | HCP 1200 release, 7T, with the 3T anatomy | `<sid>_7T` |
| `retest` | HCP Retest, with its own anatomy | `<sid>_retest` |
| `nsd`, `nsd2` | NSD diffusion run 1 or 2 | `<sid>_nsd`, `<sid>_nsd2` |

Diffusion data and anatomy of one session share one space, so there is no registration.

## HCP crop

1. **Surfaces.** White and pial surfaces on the fsLR 32k mesh. The normal of a vertex points from white to pial.
2. **Areas.** V1, V2 and V3 from the atlas of Wang et al. (2015) on the same mesh.
   `assets/fslr32k_cortex_index.npz` lists the cortical vertices of the standard mesh and holds no subject data.
3. **Box.** All V1 to V3 white-surface vertices plus `crop_margin_mm` (12 mm).
4. **Tissue maps.** `aparc+aseg` is split into white matter, gray matter and CSF. Brainstem, ventral diencephalon,
   corpus callosum and optic chiasm count as white matter. Background counts as CSF. The masks are averaged into
   partial-volume fractions on the 1.25 mm grid, as is the signed distance to the white-matter boundary.
5. **Normal field.** Voxels within 5 mm of the white surface get the inward normal of the nearest vertex.
6. **Retinotopy.** Polar angle, eccentricity and variance explained from the HCP 7T pRF results, fitted on all runs
   and on each half.
7. **Diffusion.** b-values are rounded to the nearest 1000.

7T scans (1.05 mm) are low-pass filtered and resampled to the same 1.25 mm box.

## NSD crop

- Native white and pial surfaces and each subject's own `prf-visualrois` areas.
- One pRF fit per subject, so there is no noise ceiling.
- The 0.8 mm diffusion data are resampled to 1.25 mm without extra smoothing. b-values are rounded to the nearest
  500. The x component of the b-vectors is flipped (`nsd.flip_x`).
- The group-average key is carried from HCP to each subject through fsaverage.

## Atlas key

The atlas of Benson et al. (2014) predicts polar angle, eccentricity and area from cortical folding. Each vertex
takes the value of the nearest fsaverage vertex. Polar angles are converted to the convention of the measured maps,
0 degrees on the right horizontal meridian and 90 degrees on the upper vertical meridian.

## Low-quality protocols

Each protocol of `config.yaml` is made from the session's own full scan. D64, D32 and D12 only leave out volumes, so
they contain measured data without resampling or added noise.

1. **Volumes.** The first `n_b0` b=0 volumes and, for each shell, a fixed subset of directions chosen by greedy
   farthest-point sampling.
2. **Voxel size.** A Gaussian low-pass with FWHM = sqrt(out² - in²) mm, then trilinear resampling.
3. **Noise.** With `snr` set, Rician noise with sigma = mean white-matter b=0 signal / snr is added after
   resampling. The noise is fixed per subject.

`NATIVE` is a scan as acquired, without simulation.

## Network input

All networks work on the 1.25 mm crop grid.

- **fODF input** (FODRefine and FOD-Net): the `csd` fODF of the protocol, 45 spherical harmonic coefficients.
- **Signal input** (signal U-Net and voxel MLP): the signal of each shell in `shells_in` divided by the mean b=0,
  clipped to [0, 2] and fitted with spherical harmonics of order 4, 15 coefficients per shell, with a
  Laplace-Beltrami penalty of 0.006. A missing shell is zero.
- **Anatomy:** white matter, gray matter and CSF fractions, signed distance / 5 mm clipped to [-2, 2], and the
  inward normal. FOD-Net and the no-anatomy ablation do not use it.

## Classical fODFs

All fODFs use DIPY's legacy `descoteaux07` basis and are zero-padded to order 8, 45 coefficients. They are fitted
where the white-matter fraction exceeds `wm_mask_thr` and interpolated to the 1.25 mm grid before tracking. A fit
uses the highest even order up to 8 with at least 1.3 directions per coefficient. Response functions come from the
300 voxels with the highest fractional anisotropy in white matter.

| Method | Fit |
|---|---|
| `msmt_csd` | Multi-shell multi-tissue CSD of the full scan, the reference |
| `csd` | Single-shell CSD on the highest shell, or multi-shell CSD with two or more shells |
| `rumba` | RUMBA-SD |
| `csd_mppca` | MP-PCA denoising, then `csd` |
| `csd_interp` | Interpolation of the diffusion images to 1.25 mm, then `csd` |

DIPY solves multi-shell CSD and RUMBA-SD one voxel at a time. `recon.py` solves all voxels together, with ADMM for
CSD and with DIPY's own iterations for RUMBA-SD, on the CPU or on CUDA.
