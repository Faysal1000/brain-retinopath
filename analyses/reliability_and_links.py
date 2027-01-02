"""Reference against the proximity-only control, test-retest reliability, ACC gain against RSI gain, streamline lengths.

Input: scores of the main runs (RESULTS_ROOT). Output: reliability_and_links.csv.
Run: python analyses/reliability_and_links.py
"""

from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import CORE, FODNET_RUN, N_BOOT, NULLS, PAIRS, RUNS, read_scores, seed_mean, write_results
from retinopath import stats

SEED = 2026
test = partial(stats.paired_test, n_boot=N_BOOT)


def row(part, item, null="", protocol="", n_train="", **values):
    return dict(part=part, item=item, null=null, protocol=protocol, n_train=n_train) | values


def proximity_tests(reference, control):
    """H1 for each axis and area pair, and for the pooled RSI."""
    add, rows = partial(row, "H1 against the proximity bound"), []
    for pair in PAIRS:
        for quantity, name in (("dlogecc", "eccentricity"), ("dang", "polar angle")):
            first, second = (table[f"rsi_{quantity}_{pair}"] for table in (reference, control))
            result = test(first, second.reindex(first.index), "greater")
            rows.append(add(f"{name}, {pair}", bound_median=second.median(), p_holm=np.nan, **result))
    for result, p_holm in zip(rows, stats.correct([result["p"] for result in rows])):
        result["p_holm"] = p_holm
    for null, column in NULLS.items():
        first, second = reference[column], control[column].reindex(reference.index)
        both = first.notna() & second.notna()
        above = dict(bound_median=control[column].median(), share_above=float((first > second)[both].mean()))
        rows.append(add("pooled RSI", null, **above, **test(first, second, "greater")))
    return rows


def icc(scores):
    """ICC(2,1) of an array with one row per subject and one column per scan."""
    n, mean = len(scores), scores.mean()
    between = 2 * ((scores.mean(1) - mean) ** 2).sum() / (n - 1)
    scans = n * ((scores.mean(0) - mean) ** 2).sum()
    error = ((scores - scores.mean(1, keepdims=True) - scores.mean(0) + mean) ** 2).sum() / (n - 1)
    return (between - error) / (between + error + 2 * (scans - error) / n)


def reliability(item, null, first, second):
    pair = pd.concat([first, second], axis=1, keys=["first", "second"]).dropna()
    scores, difference = pair.to_numpy(), (pair["second"] - pair["first"]).to_numpy()
    rng = np.random.default_rng(SEED)
    boot = [icc(scores[rng.integers(0, len(scores), len(scores))]) for _ in range(N_BOOT)]
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    spread = difference.std(ddof=1)
    return row(
        "reliability",
        item,
        null,
        n=len(scores),
        median=float(np.median(difference)),
        first_median=pair["first"].median(),
        second_median=pair["second"].median(),
        p=test(pair["second"], pair["first"])["p"],
        icc=icc(scores),
        icc_lo=low,
        icc_hi=high,
        within_sd=spread / np.sqrt(2),
        loa_lo=difference.mean() - 1.96 * spread,
        loa_hi=difference.mean() + 1.96 * spread,
        spearman=spearmanr(*scores.T)[0],
    )


def reliability_rows(reference):
    retest = read_scores(RUNS[100], "retest_rsi.csv").set_index("sid")
    with_nsd = (FODNET_RUN / "external_nsd.csv").exists()  # the public scores leave out NSD
    if with_nsd:
        runs = read_scores(FODNET_RUN, "external_nsd.csv"), read_scores(RUNS[100], "external_nsd_run2.csv")
        first, second = (table[table.method == "csd"].set_index("sid") for table in runs)
    for null, column in NULLS.items():
        yield reliability("HCP retest, reference", null, reference[column].reindex(retest.index), retest[column])
        if with_nsd:
            yield reliability("NSD run 1 and run 2, CSD", null, first[column], second[column].reindex(first.index))


def gain_correlations(csd):
    for n_train, run, variants in ((12, RUNS[12], ("path", "voxel")), (100, FODNET_RUN, ("path", "voxel", "fodnet"))):
        learned = read_scores(run, "learned.csv")
        for protocol in CORE:
            base = csd[csd.protocol == protocol].set_index("sid")
            for variant in variants:
                scores = learned[(learned.protocol == protocol) & (learned.variant == variant)]
                scores = scores.groupby("sid")[["acc", *NULLS.values()]].agg(seed_mean)
                for null, column in NULLS.items():
                    gain = (scores[["acc", column]] - base[["acc", column]].reindex(scores.index)).dropna().to_numpy()
                    rho, p = spearmanr(*gain.T)
                    rng = np.random.default_rng(SEED)
                    boot = [spearmanr(*gain[rng.integers(0, len(gain), len(gain))].T)[0] for _ in range(2000)]
                    low, high = np.percentile(boot, [2.5, 97.5])
                    values = dict(n=len(gain), median=rho, p=p, ci_lo=low, ci_hi=high)
                    yield row("ACC gain against RSI gain", variant, null, protocol, n_train, **values)


def lengths(table, item, protocol, n_train=""):
    """Median length and counts of the V1-V3 streamlines."""
    scores = table.groupby("sid")[["length_median", "n_pairs", "n_valid"]].mean()
    medians = dict(length_mm=scores.length_median.median(), n_pairs=scores.n_pairs.median())
    values = dict(n=len(scores)) | medians | dict(n_valid=scores.n_valid.median())
    return row("length and counts", item, protocol=protocol, n_train=n_train, **values)


def length_rows(reference, control, csd):
    yield lengths(reference.reset_index(), "reference", "REF")
    yield lengths(control.reset_index(), "proximity bound", "REF")
    sweeps = {n: read_scores(RUNS[n], "degradation.csv") for n in (12, 100)}
    learned = {n: pd.concat([read_scores(RUNS[n], "learned.csv"), sweeps[n]]) for n in (12, 100)}
    fodnet = read_scores(FODNET_RUN, "learned.csv").query("variant == 'fodnet'")
    for n_train, table, variants in (
        ("", pd.concat([csd, sweeps[12].query("method == 'csd'")]), ("csd",)),
        (12, learned[12], ("voxel", "path")),
        (100, pd.concat([learned[100], fodnet]), ("signal", "mlp", "fodnet", "voxel", "path")),
    ):
        for variant in variants:
            for protocol in CORE + ["D12"]:
                chosen = table[(table.protocol == protocol) & (table.variant == variant)]
                if len(chosen):
                    yield lengths(chosen, variant, protocol, n_train)


def main():
    table = read_scores(RUNS[12], "h1_reference.csv")
    reference, control = (table[table.method == name].set_index("sid") for name in ("msmt_csd", "proximity"))
    csd = read_scores(RUNS[12], "protocols.csv").query("method == 'csd'")
    rows = proximity_tests(reference, control) + list(reliability_rows(reference))
    rows += [*gain_correlations(csd), *length_rows(reference, control, csd)]
    write_results(pd.DataFrame(rows), "reliability_and_links.csv")


if __name__ == "__main__":
    main()
