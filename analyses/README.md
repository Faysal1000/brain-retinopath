# Analyses

These scripts compute the numbers in the paper's tables and figures. Run them from the repository root with `python analyses/<script>`.

Results are written to `outputs/analyses/`. The results of the paper and the scores of each person are on
[Hugging Face](https://huggingface.co/Faysal1000/brain-retinopath/tree/main/scores).

## Main runs

Input: the scores of the main runs.

| Script | Result | Used in |
|---|---|---|
| `two_null_tests.py` | `two_null_tests.csv` | Table 4, Figs. 5 and 6, Tables S2, S3, S5, S14 |
| `geodesic_null.py` | `geodesic_null.csv` | Table 3, Tables S1, S7, S13 |
| `fodnet_and_robustness.py` | `fodnet_acquired.csv`, `fodnet_recovery.csv`, `h2_threshold.csv`, `scored_share.csv` | Tables S5, S13, Section 5.10 |
| `vertex_coverage.py` | `vertex_coverage.csv` | Table S13 |
| `seed_and_ratio_stats.py` | `ratio_ci.csv`, `seed_tests.csv` | Tables S5, S12 |
| `reliability_and_links.py` | `reliability_and_links.csv` | Table S15 |

Download the scores, or copy `outputs/results/` of your own runs to folders with the same names (`train12`, `train35`,
`train100` and `train100_fodnet`).

```bash
hf download Faysal1000/brain-retinopath --include "scores/*" --local-dir outputs
gunzip -r outputs/scores/main_run
```

`RESULTS_ROOT` sets another folder. Scores of single NSD subjects are not shared, because the terms do not allow it. The
scripts then leave out NSD.

## Controls of the index

Input: the prepared scans of the main code (notebook 02) and the scores of the main runs.

| Script | Result | Used in |
|---|---|---|
| `known_connections.py run`, then `stats` | `known_connections.csv` | Fig. 3, Table S6 |
| `uninformative_tracking.py run`, then `stats` | `uninformative_tracking.csv` | Table S7 |
| `joint_null_check.py` | `joint_null_check.csv` | Table S6 |
| `joint_null_controls.py` | `joint_null_controls.csv` | Table S9 |

## Separate tracking run

Input: the prepared scans and the trained networks in `outputs_train12`, `outputs_train35` and `outputs_train100`. Run the
scripts in this order.

| Script | Result | Used in |
|---|---|---|
| `separate_run.py <run>` | Tractograms of CSD of several orders and of the networks | |
| `score_strong_csd.py` | Scores of each person | |
| `strong_csd_tests.py` | `strong_csd_tests.csv`, `strong_csd_levels.csv` | Figs. 6, 7 and 10, Table 4, Tables S8, S9 |
| `equal_geometry.py`, `matched_length.py` | Comparisons in each person | Fig. S3 |
| `equal_geometry_stats.py` | `equal_geometry.csv`, `equal_geometry_finer_groups.csv` | Table 5, Fig. 7, Tables S6, S10, S13 |
| `score_extra_runs.py <run>`, then `stats` | `extra_runs.csv` | Table 5, Figs. 7 and 12, Tables S11, S13, S14 |
| `own_map.py 3t`, `7t`, then `stats` | `own_map.csv` | Fig. 9, Tables S11, S13 |
| `csd_settings.py` | `csd_settings.csv` | Table S11 |
| `visual_field_pairs.py` | `visual_field_pairs.npz` | Fig. 4 |
| `distance_bins.py` | `distance_bins.csv` | Fig. S2 |
| `noise_7t.py` | `noise_7t.csv` | Section 5.9 |
| `solver_agreement.py SID ...` | `solver_agreement.csv` | Supplementary Section 8 |

`separate_run.py` and `score_extra_runs.py` list their runs at the top. `common.py` holds the paths and the functions that
several scripts share.
