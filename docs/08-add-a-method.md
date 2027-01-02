# Add your own method

A method only has to return an fODF for each degraded scan. Tracking and scoring are fixed. Run notebooks 01 to 04
first, so that the crops, the reference and the CSD scores exist.

## 1. Write the fODFs

```python
from retinopath.core import load_config
from retinopath import pipeline as PL

cfg = load_config(dev_mode=False)
test = [PL.session(sid) for sid in PL.make_subject_lists(cfg)["test"]]

for session in test:
    anat = PL.load_anat(cfg, session)
    for protocol in cfg.clinical_protocols:
        scan = PL.protocol(cfg, session, protocol, anat)  # dwi, bvals, bvecs, affine, pve
        sh = my_method(scan)  # (45, X, Y, Z)
        PL.save_fodf(cfg, session, protocol, "net_mine", sh, scan["affine"], scan["pve"])
```

- The method name must start with `net_`.
- `sh` holds real spherical harmonics of order 8 in DIPY's legacy `descoteaux07` basis. Set it to zero where the
  white-matter fraction is at most `cfg.wm_mask_thr`.
- The grid can be that of the protocol, as above, or the 1.25 mm crop grid with `anat["affine"]` and `anat["pve"]`.
- A method that corrects the CSD fODF can read it on the crop grid with
  `PL.net_input(cfg, session, protocol, anat, "fodf")`.
- A trained method must not use subjects of the test list.

## 2. Track and score

```python
combos = [(protocol, "net_mine") for protocol in cfg.clinical_protocols]
PL.run_grid(cfg, test, combos, "mine")  # saved as outputs/results/mine.csv
```

## 3. Compare with CSD

```python
import pandas as pd
from retinopath import stats as S

mine = pd.read_csv(cfg.P.out / "results" / "mine.csv")
csd = pd.read_csv(cfg.P.out / "results" / "protocols.csv")
csd = csd[csd.method == "csd"]

tests = []
for protocol in cfg.clinical_protocols:
    for column in ("rsi_ree_all", "rsi_ree_geodesic_all"):
        x = mine[mine.protocol == protocol].set_index("sid")[column]
        y = csd[csd.protocol == protocol].set_index("sid")[column]
        x, y = x.align(y, join="inner")
        tests.append(dict(protocol=protocol, column=column, **S.paired_test(x, y)))
tests = pd.DataFrame(tests)
tests["p_holm"] = S.correct(tests.p)

for protocol, t in tests.groupby("protocol"):
    same_sign = (t["median"] > 0).nunique() == 1
    print(protocol, (t.p_holm < 0.05).all() and same_sign and (t["median"].abs() >= 0.02).all())
```

The paper corrects each family of tests over all its methods and both distances, which is stricter than this
snippet. It also recommends to

- keep the seeds and tracker settings the same for all methods,
- include CSD at several harmonic orders as a baseline,
- compare over a group of subjects, not single subjects,
- report RSI with coverage, streamline counts and lengths, the mix of area pairs and ACC,
- test mildly degraded and acquired scans as well as severely degraded ones.
