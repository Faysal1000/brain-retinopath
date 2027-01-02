# Configuration

All settings are in `config.yaml`, where each key is commented. `DEV_MODE` in a notebook, or `dev` and `full` in
`scripts/run_all.sh`, selects the block that is merged over the top-level keys. The `dev` run keeps its files apart
in `data/cache/dev` and `outputs/dev`.

## Subject lists

- Lists are drawn once with `seed` and saved to `outputs/subjects.json`. Delete that file after changing any `n_*`.
- `-1` takes every subject that qualifies. `n_val` must be a number.
- Validation subjects are drawn first. A larger `n_train` keeps all subjects of a smaller one.
- `development_subjects` never enter a test, training or validation list of the full run.

## Training size

Each training size is a separate run with its own output folder. For 35 subjects set `n_train: 35`,
`paths.out: outputs_train35` and `variants: [path, voxel]`, then run `run_all.sh full`. The paper uses 12, 35 and 100
subjects, with more variants at 100. The runs share `data/`. Afterwards restore `n_train` and `paths.out` and run
notebooks 09 and 10 again to collect every size listed in `training_size_runs`.

## Protocols

```yaml
P2: {shells: {1000: 32}, voxel: 2.0}          # b-value: number of directions, voxel size in mm
P3: {shells: {1000: 20}, voxel: 2.5, snr: 15} # snr adds Rician noise at this b=0 white-matter SNR
```

`all` keeps every direction of a shell. The voxel size must be at least 1.25 mm. `clinical_protocols` are the core
protocols, on which every network runs. `sweep_protocols` are also scored with the `path` and `voxel` networks.
`extra_protocols` are used only for training.

## What a change needs

| Keys | After a change |
|---|---|
| `seed`, `hemis`, `protocols`, `n_b0`, `crop_margin_mm`, `ref_voxel`, `sh_order_*`, `shells_in`, `ref_model`, `wm_mask_thr`, `rumba_iters`, `nsd.flip_x` | Delete `data/cache`. The code stops and names the key. Adding or removing a protocol needs nothing |
| `tracking.*`, `seeds_per_vertex`, `nsd.seeds_per_vertex` | Nothing. Tractograms are tracked again |
| `prf.*`, `n_null`, `stats.*`, `nsd.ecc_max` | Nothing. Scores are recomputed |
| `model.*`, `patch`, `base_channels`, `train_protocols` | Delete the run folders in `outputs/models/` |

`sh_order_in`, `sh_order_out` and `shells_in` also set the network size, so they need both.

## Settings chosen on the development subjects

14 HCP subjects with retinotopy, listed in `development_subjects`, served to choose the method and its settings.
They are excluded from the test set. The development runs used the left hemisphere, 12 training and 3 validation
subjects, and P1 to P3. The choices were made from these runs:

- **Input.** The network corrects the CSD fODF. A U-Net that read the diffusion signal stayed below CSD on P1.
- **Anatomy channels.** Kept because they lowered the validation loss.
- **Path loss.** Cone of 20 degrees, equal to the turning limit of the tracker, and weight 1. A 45 degree cone
  lowered the RSI in the first runs. A loss on fODF shape and a one-step direction loss were not adopted.
- **Seeds.** `path` and `voxel` are trained with three seeds because the RSI varies between training runs.
- **Sampling threshold.** `tracking.pmf_threshold` is 0.7 instead of DIPY's default of 0.1. Of 0.1, 0.3, 0.5, 0.7 and
  0.9, it was the highest that kept more than half of the reference streamlines. It also separated the two training
  losses more clearly than 0.1, and results at 0.1 are reported too.
