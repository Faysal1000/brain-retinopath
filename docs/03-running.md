# Running

The full experiment runs on Linux with an NVIDIA GPU and was developed on a DGX Spark with CUDA 13. The small `dev`
configuration also runs on macOS with Apple silicon. The device is chosen automatically.

## Setup

Python 3.12 or 3.13 is required. `scripts/setup.sh` creates `.venv`, installs the pinned packages and registers the
`retinopath` Jupyter kernel.

```bash
brew install python@3.12                                                   # macOS, if needed
sudo apt install -y python3 python3-venv python3-pip python3-dev git tmux  # Linux
bash scripts/setup.sh                                                      # PYTHON=python3.12 selects Python
```

Then add the HCP keys to `.env` as described in [02-data.md](02-data.md).

## Run

```bash
bash scripts/download_data.sh [dev]                    # all data of the configuration
bash scripts/run_all.sh dev|full                       # notebooks 00 to 10 in order
bash scripts/run_notebook.sh 03_retinotopy_metric      # one notebook with its saved DEV_MODE
```

The scripts run copies of the notebooks, save them to `outputs/executed/` and print progress. Notebooks can also be
run by hand in Jupyter with the `retinopath` kernel. `DEV_MODE` is set in the first cell.

| Notebook | Does | Writes to `outputs/results/` |
|---|---|---|
| `00_env_check` | Versions, device, HCP keys | |
| `01_download_data` | Downloads, subject lists | |
| `02_preprocessing` | Crops, reference fODFs, network inputs | |
| `03_retinotopy_metric` | Reference tractogram and proximity-only control (H1) | `h1_reference.csv` |
| `04_protocol_map` | Classical methods on every protocol | `protocols.csv` |
| `05_training` | All networks, saved in `outputs/models/` | |
| `06_inference_eval` | Networks on the core protocols and the sweeps | `learned.csv`, `path_error.csv`, `degradation.csv` |
| `07_external_tests` | HCP 7T, HCP Retest, NSD | `external_*.csv`, `retest_*.csv`, `nsd_run_overlap.csv` |
| `08_ablations_robustness` | Other analysis choices, sampling threshold, ablations | `robustness.csv`, `sampling.csv` |
| `09_stats_figures_tables` | Tests and summary tables | `*_tests.csv`, `*_results.csv` |
| `10_figures` | Figures from saved files, in `outputs/figures/` | |

The two-null verdicts, CSD of higher harmonic orders and the controls of the index are in
[analyses/](../analyses/README.md).

## Stopping and resuming

A run can be stopped at any time with Ctrl-C. The same command continues it.

- Downloads, crops, fODFs, tractograms and scores are reused when their files exist.
- A training run saves a checkpoint when it is interrupted and every `model.ckpt_minutes`, and resumes from it.
- To redo a step, delete its files in `data/cache/` or its run folder in `outputs/models/`.

## GPUs and nodes

- `batch_size` sets the training batch. Each epoch line reports the hours left and the peak GPU memory.
- Per-session steps run on `n_jobs` CPU cores. Network inference runs `gpu_jobs` sessions at a time.
- `multi_gpu: jobs` trains one network per GPU. `multi_gpu: ddp` trains each network on all GPUs.
- `nodes:` spreads training over several machines. They need passwordless SSH, the same project path and shared
  `data/` and `outputs/`.

## Troubleshooting

- **PyTorch does not see the GPU.** `torch.version.cuda` should be `13.0`. Reinstall with
  `.venv/bin/pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130`, or give
  another wheel index with `TORCH_INDEX=<url> bash scripts/setup.sh`.
- **"config.yaml changed in [...]".** Delete `data/cache` or restore the value. See
  [04-configuration.md](04-configuration.md).
- **Download errors.** Run the same command again. For access errors, check the keys in `.env`.
- **Out of GPU memory.** Lower `batch_size`, `patch` or `base_channels`.
- **Native crash on macOS.** PyTorch and DIPY each load OpenMP. Keep the single PyTorch thread set in `core.py` and
  the separate tracker process in `track.py`.
