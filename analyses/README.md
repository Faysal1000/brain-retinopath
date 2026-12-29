# Supplementary analyses

Scripts for the additional analyses of the paper: Supplementary Tables S4 and S9-S17 and Fig. S7, Table 5 and the geodesic-null
columns of Tables 3 and 4. All but the last three scripts of the table read only the per-subject result tables
written by notebooks 06, 07 and 09.
`uninformative_tracking.py` tracks and scores fODFs without directional information in every test subject; it needs six small
files per subject (surfaces, segmentation, brain mask) but no diffusion data.

| Script | Output | Table |
|---|---|---|
| `seed_and_ratio_stats.py` | `ratio_ci.csv`, `seed_tests.csv` | S9: recovery-ratio CIs, per-seed tests |
| `fodnet_and_robustness.py` | `fodnet_tests.csv`, `fodnet_recovery.csv`, `h2_threshold.csv`, `scored_share.csv`, `scored_share_tests.csv` | S10-S12: FOD-Net, H2 threshold, scored share |
| `review_checks.py` | `review_checks.csv` | S13: H4a on the sweep protocols, sampling threshold 0.1 vs 0.7, vertex coverage, geodesic null |
| `geodesic_null.py` | `geodesic_null.csv` | Tables 3-5, S4, S14-S15, S17c: every RSI test that compares methods, under the straight-line and the geodesic null; every method against CSD with the geodesic null; 100 against 12 training subjects; the two parts of the RSI; alternative keys; differences to CSD within area pairs and at a fixed mix of pairs |
| `reliability_and_links.py` | `reliability_and_links.csv` | S16: H1 against the proximity bound, test-retest reliability, ACC gain against RSI gain, streamline lengths, signal-input networks |
| `solver_agreement.py` | `solver_agreement.csv` | Appendix B: agreement of the batched MSMT-CSD solver with DIPY's |
| `uninformative_tracking.py` | per-subject results in `TRACKING_OUT` | tracking without directional information, both nulls |
| `uninformative_tracking_stats.py` | `uninformative_tracking.csv` | S17a, S17b, Fig. S7: group statistics of the above, and the methods against it |

Set `RESULTS_ROOT` to a folder that holds the `outputs` folders of the runs under these names:

```
RESULTS_ROOT/run/results/                 12 training subjects (the primary run; review_checks.py also needs degradation.csv and sampling.csv; geodesic_null.py needs degradation.csv in all three run folders; reliability_and_links.py needs retest_rsi.csv and external_nsd_run2.csv in outputs_train100/results)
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

Outputs are written next to the scripts (or to `ANALYSES_OUT`). Bootstrap: B = 10,000, seed 2026.
