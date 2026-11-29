# Learned fODF enhancement recovers retinotopic V1–V2–V3 connectivity lost on degraded clinical-grade diffusion MRI

Short association fibres between visual areas V1, V2 and V3 link cortical points that represent the same location
of the visual field. Tractography on high-quality diffusion MRI shows this organisation. As the scan is degraded
towards clinical-grade protocols (fewer directions, larger voxels, more noise), tractography with classical CSD
loses part of it. This repository measures that loss against each person's own measured retinotopy and tests
whether a network that enhances the CSD fibre orientation distribution of the degraded scan wins it back, and
whether the gain grows with how much was lost. The network is trained with a voxel loss alone and with an added
path-consistency loss, on 12, 35 and 100 training subjects.

The code name is `retinopath`. Background, method and design are in [docs/01-overview.md](docs/01-overview.md).

## Layout

| Path | Contents |
|---|---|
| `config.yaml` | All paths and settings, each documented in place |
| `notebooks/` | The experiment, `00` to `10`, run in order |
| `src/retinopath/` | Library used by the notebooks |
| `scripts/` | Setup, data download, running the notebooks |
| `docs/` | Documentation (list below) |
| `data/`, `outputs/` | Created at run time, not tracked |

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

## Data terms

The Human Connectome Project and Natural Scenes Dataset data are not redistributed here and must not be committed.
See [docs/02-data.md](docs/02-data.md) for the terms and the required acknowledgements.
