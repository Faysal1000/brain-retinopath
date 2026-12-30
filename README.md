# An in-vivo retinotopic benchmark for tractography on low-quality diffusion MRI

Code for the paper _An in-vivo retinotopic benchmark for tractography on low-quality diffusion MRI_

Short association fibres between visual areas V1, V2 and V3 link cortical points that represent the same location
of the visual field. This repository turns that organisation into a benchmark for tractography. Each V1–V3
streamline is scored against the person's own measured 7T retinotopy (HCP pRF maps) with the retinotopic
specificity index (RSI), which compares its endpoint error with surrogates at the same cortical distance. The
distance is measured in a straight line and along the surface, and a result counts only when it is significant and large enough with both.
The pRF maps are never used as network input or target.

The benchmark covers 164 test subjects, 12 simulated low-quality protocols (fewer directions, larger voxels, more
noise) and two acquired datasets (HCP 7T diffusion and the Natural Scenes Dataset). Methods scored with the same
seeds and tracker: classical CSD, RUMBA-SD, CSD after MP-PCA denoising or interpolation, FOD-Net (Zeng et al. 2022,
re-implemented), a signal U-Net, a voxel-wise MLP, and the CSD-correcting network FODRefine trained with a voxel loss
(`voxel`) or with an added path-consistency loss (`path`), on 12, 35 and 100 training subjects.

The code name is `retinopath`. Background, method and design are in [docs/01-overview.md](docs/01-overview.md).

## Layout

| Path                | Contents                                         |
| ------------------- | ------------------------------------------------ |
| `config.yaml`       | All paths and settings, each documented in place |
| `notebooks/`        | The experiment, `00` to `10`, run in order       |
| `src/retinopath/`   | Library used by the notebooks                    |
| `analyses/`         | Two-null tests, controls of the index, statistics |
| `scripts/`          | Setup, data download, running the notebooks      |
| `docs/`             | Documentation (list below)                       |
| `data/`, `outputs/` | Created at run time, not tracked                 |

## Run on macOS (Apple silicon)

Uses the MPS device. Intended for the small test configuration (`dev:` block of `config.yaml`: a few subjects,
one hemisphere, short training).

```bash
bash scripts/setup.sh
```

```bash
cp .env.example .env    # then add your HCP keys, see docs/02-data.md
```

```bash
bash scripts/download_data.sh dev
```

```bash
bash scripts/run_all.sh dev
```

## Run on NVIDIA DGX Spark (Linux aarch64, CUDA 13)

```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip python3-dev git tmux
```

```bash
git clone https://github.com/Faysal1000/brain-retinopath.git retinopath && cd retinopath
```

```bash
bash scripts/setup.sh
```

```bash
cp .env.example .env    # then add your HCP keys, see docs/02-data.md
```

```bash
bash scripts/download_data.sh
```

```bash
bash scripts/run_all.sh full
```

`run_all.sh` executes the eleven notebooks in order, printing their output live (progress bars, training
progress with hours left), and saves executed copies to `outputs/executed/`. It can be
stopped at any time; running the same command again continues from where it stopped. The notebooks can also be
opened in Jupyter with the `retinopath` kernel and run by hand (`DEV_MODE` is set in the first cell).

## Documentation

Read the pages in order; each builds on the ones before it.

1. [Overview](docs/01-overview.md): the question, what we do, hypotheses, pipeline and network diagrams, notebooks
2. [Data](docs/02-data.md): datasets, access, download, terms of use
3. [Running](docs/03-running.md): setup, stopping and resuming, GPUs, troubleshooting
4. [Configuration](docs/04-configuration.md): settings and what changing them costs
5. [Preprocessing](docs/05-preprocessing.md): crops, tissue maps, retinotopy, protocol simulation, network inputs, classical fODFs
6. [Network](docs/06-network.md): architectures, path-consistency loss, variants, training
7. [Scoring](docs/07-scoring.md): tractography, retinotopic scores, statistics
8. [Code](docs/08-code.md): files, modules, cached steps, outputs, file formats
9. [Development experiments](docs/09-development.md): how the network and the loss settings were chosen

## FOD-Net

`model.FODNet` re-implements the published FOD-Net architecture (Zeng et al., Medical Image Analysis 79:102431, 2022) from its paper and code (https://github.com/ruizengalways/FOD-Net, CC BY-NC-SA 4.0); with the same weights its
output matches the authors' code to 1e-15. It is trained on our data with the same subjects, steps and model
selection as the other networks (variant `fodnet`, see [docs/06-network.md](docs/06-network.md)). Cite Zeng et al.
(2022) when you use it.

## Trained networks

The weights of all 25 trained networks, with a loader and a model card, are on Hugging Face:
https://huggingface.co/Faysal1000/brain-retinopath

## Data terms

The Human Connectome Project and Natural Scenes Dataset data are not redistributed here and must not be committed.
See [docs/02-data.md](docs/02-data.md) for the terms and the required acknowledgements.

## License

MIT (see [LICENSE](LICENSE)), except the FOD-Net re-implementation (`model.FODNet`). It follows the authors' published code,
which is licensed under CC BY-NC-SA 4.0, and is available under those terms.
