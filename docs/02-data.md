# Data

All data are public. None are stored in this repository.

| Dataset | Used for | Access |
|---|---|---|
| HCP Young Adult 3T diffusion and surfaces | Reference, simulated protocols, training | Account, data use terms, S3 keys |
| HCP 7T retinotopy (OSF bw9ec) | Retinotopy of the test subjects | Open |
| HCP 7T diffusion and HCP Retest | Acquired scans, reproducibility | Same S3 keys |
| Natural Scenes Dataset (NSD) | Acquired scans of other people | Open S3 bucket after the access form |
| Benson 2014 atlas and HCP standard spheres | Atlas key, carrying maps between meshes | Open |

## Access

1. Create an account at https://balsa.wustl.edu and accept the WU-Minn HCP Open Access Data Use Terms.
2. On the HCP Young Adult page, request AWS S3 access.
3. Run `cp .env.example .env` and fill in the two keys. Git ignores `.env`.
4. For NSD, submit the access form at https://naturalscenesdataset.org. Downloading needs no key.

## Download

```bash
bash scripts/download_data.sh        # full configuration
bash scripts/download_data.sh dev    # small test run
```

The full configuration with 12 training subjects is about 336 GB. One HCP 3T subject is about 1.4 GB, one 7T scan
1.1 GB and one NSD run 4.1 GB. A stopped download continues where it was when you run the command again.
`CONNECTIONS=1024` opens more parallel connections than the default of 256.

Files are stored in `data/hcp`, `data/nsd` and `data/osf`. Processed files of each scan go to `data/cache`.

## Terms

- **HCP:** share data and results of single subjects only under the same terms. Acknowledge: "Data were provided by the Human Connectome Project, WU-Minn
  Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH
  Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell Center for
  Systems Neuroscience at Washington University."
- **NSD:** research use only, no redistribution. Cite Allen et al. (2022) and acknowledge NSF IIS-1822683 and NSF
  IIS-1822929.

Never commit raw data or files derived from single subjects. The scores of the HCP subjects are on
[Hugging Face](https://huggingface.co/Faysal1000/brain-retinopath).
