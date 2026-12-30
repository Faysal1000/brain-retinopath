# Supplementary analyses

Scripts for the two-null benchmark tables and the controls of the index. Most of them read only the per-subject result tables written by
notebooks 06, 07 and 09. `known_connections.py` and `uninformative_tracking.py` run in every test subject; they need six small files per
subject (surfaces, segmentation, brain mask) but no diffusion data.

| Script | Output | Used in |
|---|---|---|
| `two_null_tests.py` | `two_null_tests.csv` | Tables 4 and 5, Figs. 4 and 6, Fig. 9c, S3, S4, S6, S11b: every method against CSD, loss of CSD, noise, training size, FOD-Net, acquired scans and the established contrasts at a fixed mix of area pairs, Holm-corrected over both nulls |
| `geodesic_null.py` | `geodesic_null.csv` | Table 3, S2, S8c, S10: hypothesis tests with both nulls, area pairs, alternative keys |
| `known_connections.py` | per-subject results in `KNOWN_OUT`, `known_connections.csv` | Fig. 3c, S7: synthetic connections with known ends |
| `uninformative_tracking.py` | per-subject results in `TRACKING_OUT` | tracking without directional information, both nulls |
| `uninformative_tracking_stats.py` | `uninformative_tracking.csv` | S8a, S8b, Fig. S2: group statistics of the above |
| `fodnet_and_robustness.py` | `fodnet_tests.csv`, `fodnet_recovery.csv`, `h2_threshold.csv`, `scored_share.csv`, `scored_share_tests.csv` | S6, S10: FOD-Net, minimum loss in H2, share of streamlines with valid ends |
| `review_checks.py` | `review_checks.csv` | S10: H4a on the sweep protocols, sampling threshold 0.1, vertex coverage |
| `seed_and_ratio_stats.py` | `ratio_ci.csv`, `seed_tests.csv` | S9: recovery ratio, per-seed tests |
| `reliability_and_links.py` | `reliability_and_links.csv` | S12: reference against the proximity-only control, test-retest reliability, ACC gain against RSI gain, streamline lengths |
| `solver_agreement.py` | `solver_agreement.csv` | Supplementary Section 7: agreement of the batched MSMT-CSD solver with DIPY's |

Run `fodnet_and_robustness.py` before `two_null_tests.py`, which reads the path-error tests of FOD-Net from `fodnet_tests.csv`.

Set `RESULTS_ROOT` to a folder that holds the `outputs` folders of the runs under these names:

```
RESULTS_ROOT/run/results/                 12 training subjects (review_checks.py also needs degradation.csv and sampling.csv; geodesic_null.py needs degradation.csv in all three run folders; reliability_and_links.py needs retest_rsi.csv and external_nsd_run2.csv in outputs_train100/results)
RESULTS_ROOT/outputs_train35/results/     35 training subjects
RESULTS_ROOT/outputs_train100/results/    100 training subjects
RESULTS_ROOT/fodnet_train100/results/     100 training subjects, result files that include the fodnet variant
```

```bash
RESULTS_ROOT=/path/to/results python analyses/fodnet_and_robustness.py
```

Tracking without directional information (a few minutes per subject; the shards can run in parallel):

```bash
export TRACKING_OUT=/path/to/output
python analyses/uninformative_tracking.py download
python analyses/uninformative_tracking.py run 0 1        # shard 0 of 1
RESULTS_ROOT=/path/to/results python analyses/uninformative_tracking_stats.py
```

Synthetic connections (about 10 s per subject; after the download step above):

```bash
export KNOWN_OUT=/path/to/output RESULTS_ROOT=/path/to/results
python analyses/known_connections.py run 0 1
python analyses/known_connections.py stats
```

Outputs are written next to the scripts (or to `ANALYSES_OUT`). Bootstrap: B = 10,000, seed 2026.
