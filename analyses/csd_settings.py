"""CSD of orders 6 and 8 with other settings of the non-negativity constraint, against CSD and the networks.

In the 40 subjects with 3T and 7T scans, at a sampling threshold of 0.7.

Input: the runs csd_settings_3t and csd_settings_7t of separate_run.py.
Output: outputs/separate_run/csd_settings/, one file per subject, and csd_settings.csv.
Run: python analyses/csd_settings.py
"""

import pandas as pd

from common import N_BOOT, NETWORKS, SEPARATE, Subject
from common import load_ends, read_folder, run_all, save_rows, streamline_ends
from common import subject_list, without_seed, write_results
from equal_geometry import grouped, reduction
from retinopath import stats

STORE = SEPARATE / "csd_settings"
SCANS = {"P3": ("3t", "P3"), "D12": ("3t", "D12"), "7T D12": ("7t", "D12")}
SETTINGS = ("1_0.1", "0.3_0.1", "3_0.1", "1_0.05", "1_0.2")  # weight and threshold, DIPY's defaults first
FITS = [f"csd{order}_{setting}" for order in (6, 8) for setting in SETTINGS]


def load_tracts(subject, scan, protocol):
    """{method: tract}; the fits with the default settings come from the earlier runs."""
    main, order6 = ("7t", "order6_7t") if scan == "7t" else ("main", f"order6_3t{'_P3' if protocol == 'P3' else ''}")
    sources = {name: (main, name) for name in ("csd", *NETWORKS)}
    sources |= {"csd8_1_0.1": (main, "csd8"), "csd6_1_0.1": (order6, "csd6")}
    sources |= {fit: (f"csd_settings_{scan}", fit) for fit in FITS if fit not in sources}
    stored = {run: load_ends(run, subject.sid) for run in {run for run, _ in sources.values()}}
    return {
        method: grouped(subject, *streamline_ends(stored[run], f"{protocol}|{name}|0.7"))
        for method, (run, name) in sources.items()
    }


def run(sid):
    path, rows = STORE / f"{sid}.csv", []
    if path.exists():
        return
    for label, (scan, protocol) in SCANS.items():
        subject = Subject(sid, scan)
        tracts = load_tracts(subject, scan, protocol)
        for fit in FITS:
            for first, second in [(fit, "csd"), *((network, fit) for network in NETWORKS)]:
                row = dict(scan=label, first=first, second=second)
                rows.append(row | dict(value=reduction(tracts[first], tracts[second])[0]))
    save_rows(rows, path, sid)


def group_rows():
    table = read_folder(STORE)
    table["first"] = without_seed(table["first"])
    effect = table.groupby(["scan", "first", "second", "sid"], sort=False).value.mean()
    for (scan, first, second), values in effect.groupby(level=[0, 1, 2], sort=False):
        row = dict(scan=scan, first=first, second=second)
        yield row | stats.paired_test(values, n_boot=N_BOOT)


def group_statistics():
    out = pd.DataFrame(group_rows())
    networks = out["first"].str.startswith("net")
    family = out.second.where(networks, "fits")  # all fits against CSD, and the networks against each fit
    out["p_holm"] = out.groupby([out.scan, family]).p.transform(stats.correct)
    write_results(out, "csd_settings.csv")


if __name__ == "__main__":
    run_all(run, sorted(subject_list("t7")))
    group_statistics()
