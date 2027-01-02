# Tractography, scoring and statistics

Code: [track.py](../src/retinopath/track.py), [metrics.py](../src/retinopath/metrics.py),
[stats.py](../src/retinopath/stats.py), [pipeline.py](../src/retinopath/pipeline.py) and notebook 09.

## Tractography

- 10 seeds per V1 to V3 white-surface vertex (1 in NSD), 1 mm below the surface. All methods get the same seeds.
- DIPY particle filtering tractography with the continuous map criterion on the same tissue maps and grid. Step,
  angle, length and sampling threshold are under `tracking` in `config.yaml`.
- A method name ending in `+prob` uses DIPY's plain probabilistic tracker instead.
- Each streamline end goes to the nearest white-surface vertex within 2.5 mm. A streamline is kept when its ends
  lie in two different areas among V1, V2 and V3 of one hemisphere.
- The proximity-only control ignores diffusion. It joins each seed vertex to a vertex of another area within 30 mm
  with probability proportional to exp(-distance / 5 mm).

## Retinotopic index

A vertex is used when it lies in V1 to V3, has a pRF variance explained of at least 10% and an eccentricity of 0.5
to 7 degrees (4.2 in NSD). Its visual-field position follows from polar angle and eccentricity.

- **Endpoint error:** visual-field distance between the two ends of a streamline. The same is computed for the log
  eccentricity ratio and the polar angle difference.
- **Surrogates:** one end is kept and the other is replaced by 20 random vertices of its area and hemisphere whose
  distance from the kept end is within 10% (at least 1 mm) of the real one. Distance is measured straight or along
  the white surface. Streamlines with fewer than 20 matches are left out.
- **RSI** = 1 - median(error) / median(surrogate error). 0 is no better than proximity. It needs 20 streamlines.

Maps other than the subject's own can be used as keys: the HCP group average (`template_*`) and the atlas
(`atlas_*`).

## Decision rule

A difference between methods, protocols or training sizes is **established** when, with both the straight-line and
the surface distance, it is significant after correction, has the same sign and has a median of at least 0.02. The
rule applies to the RSI pooled over the three area pairs. It is computed by
[analyses/two_null_tests.py](../analyses/two_null_tests.py).

## Other measures

- **ACC:** angular correlation of the fODF with the reference in white matter, and the median angle between main
  peaks.
- **Path error:** mean distance in mm between paths traced through a fODF and through the reference fODF, with the
  tracker of the path loss.
- **Dice and bundle adjacency** with the reference tractogram, and between two scans of one person.
- **Binned AUC** of the eccentricity matrix between two areas, and the **noise ceiling** from the two halves of the
  pRF runs.

Notebook 08 repeats the reference analysis with other pRF thresholds, null tolerances, eccentricity ranges,
tracker settings, pRF halves and cortical subsets. It also tracks with DIPY's sampling threshold of 0.1.

## Statistics of notebook 09

The subject is the unit of analysis. Training seeds are averaged within subject first. Paired differences are
tested with the Wilcoxon signed-rank test and reported with their median and bootstrap interval.

| File in `outputs/results/` | Tests | Correction |
|---|---|---|
| `confirmatory_tests.csv` | H1, H2 and H3 | Holm |
| `csd_comparison_tests.csv` | `voxel` and `path` against CSD on the core protocols | Holm |
| `degradation_tests.csv` | H4: gain over CSD against the severity of the degradation | Holm |
| `training_size_tests.csv` | The first two families at every training size | Holm |
| `pairwise_tests.csv`, `exploratory_tests.csv` | All methods against each other and against CSD | FDR |

These notebook tests use the straight-line distance. [analyses/](../analyses/README.md) repeats the tests with both.

## Result columns

Score tables have one row per subject, protocol and method. `<pair>` is `V1-V2`, `V2-V3`, `V1-V3` or `all`.

| Column | Meaning |
|---|---|
| `sid`, `kind`, `protocol`, `method` | Identifiers |
| `n_seeds`, `n_streamlines`, `n_both_cortex`, `n_pairs` | Counts. `n_pairs` join two areas |
| `length_median` | Median length of those streamlines (mm) |
| `n_valid`, `n_<pair>` | Streamlines with both ends valid |
| `rsi_ree_<pair>`, `rsi_dlogecc_<pair>`, `rsi_dang_<pair>` | RSI with the straight-line distance |
| `rsi_ree_geodesic_<pair>` | RSI with the surface distance |
| `ree_median_<pair>`, `ree_null_median_<pair>` | Endpoint and surrogate error (deg), likewise `dlogecc` and `dang` |
| `coverage_<pair>_V<k>` | Share of valid vertices of area k reached |
| `acc`, `peak_err_deg`, `wdice_ref`, `badj_ref_mm` | Comparison with the reference (HCP 3T) |
