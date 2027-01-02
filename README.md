# Do learned fiber orientations improve tractography on low-quality diffusion MRI? An in-vivo retinotopic benchmark

The benchmark tracks the short connections between visual areas V1, V2 and V3 in low-quality diffusion MRI and scores
each streamline against the same person's measured retinotopy. In the paper, learned fiber orientations improved this
tractography on scans with few directions, but only modestly over CSD of a well-chosen harmonic order, which needs no
training. Voxel-wise accuracy was informative but not sufficient to judge these connections.

It covers 164 test subjects, 12 low-quality protocols and two other acquired datasets. The methods are CSD at several
harmonic orders, RUMBA-SD, CSD after denoising or interpolation, probabilistic tracking, FOD-Net, a signal U-Net, a
voxel-wise MLP and FODRefine, our CSD-correcting network. Networks are trained on 12, 35 or 100 subjects. The package is
`retinopath`.

## Folders

| Path | Contents |
|---|---|
| `config.yaml` | All settings, documented in place |
| `notebooks/` | The experiment, `00` to `10`, run in order |
| `src/retinopath/` | Library used by the notebooks |
| `analyses/` | Scripts of the paper's tables and figures |
| `scripts/` | Setup, data download, running the notebooks |
| `docs/` | Documentation |
| `data/`, `outputs/` | Created at run time |

## Installation

Python 3.12 or 3.13. Linux with an NVIDIA GPU for the full experiment, macOS with Apple silicon for the small test
run.

```bash
git clone https://github.com/Faysal1000/brain-retinopath.git
cd brain-retinopath
bash scripts/setup.sh
```

## Data

The data are public but not included. Request HCP S3 keys at https://balsa.wustl.edu and, for the Natural Scenes
Dataset, fill in the form at https://naturalscenesdataset.org. Then add the keys to `.env`.

```bash
cp .env.example .env
```

See [docs/02-data.md](docs/02-data.md).

## Run

```bash
bash scripts/download_data.sh dev && bash scripts/run_all.sh dev    # small test run
bash scripts/download_data.sh && bash scripts/run_all.sh full       # full experiment, about 336 GB
```

A stopped run continues when the same command is run again.

## Score your own method

Write an fODF for each degraded scan. The benchmark tracks and scores it like every other method. See
[docs/08-add-a-method.md](docs/08-add-a-method.md).

## Analyses of the paper

The scripts in `analyses/` compute the numbers of the paper's tables and figures from the scores of each person. The
scores and the results are on Hugging Face (see below). [analyses/README.md](analyses/README.md) lists every script.

## Documentation

1. [Overview](docs/01-overview.md)
2. [Data](docs/02-data.md)
3. [Running](docs/03-running.md)
4. [Configuration](docs/04-configuration.md)
5. [Preprocessing and fODF reconstruction](docs/05-preprocessing.md)
6. [Networks and training](docs/06-network.md)
7. [Tractography, scoring and statistics](docs/07-scoring.md)
8. [Add your own method](docs/08-add-a-method.md)

## Trained networks and scores

https://huggingface.co/Faysal1000/brain-retinopath

## Data terms

Do not commit data of the Human Connectome Project or the Natural Scenes Dataset. The terms and the required
acknowledgments are in [docs/02-data.md](docs/02-data.md#terms).

## License

MIT, see [LICENSE](LICENSE).
