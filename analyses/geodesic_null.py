"""Hypothesis tests of notebook 09 with the straight-line and the geodesic null, area pairs and other retinotopic maps.

Input: scores of the main runs (RESULTS_ROOT). Output: geodesic_null.csv.
Run: python analyses/geodesic_null.py
"""

from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import CORE, FODNET_RUN, N_BOOT, NULLS, PAIRS, RUNS, SWEEPS
from common import at_fixed_mix, read_scores, recovery, seed_mean, seed_means, write_results
from retinopath import stats

MARGIN = 0.05  # RSI margin of the non-inferiority test
COUNTS = [f"n_{pair}" for pair in PAIRS]
STEM = {"straight-line": "rsi_ree_", "geodesic": "rsi_ree_geodesic_"}
H2 = "H2: recovery of ACC > recovery of RSI, voxel"
H3 = "H3: RSI path > voxel"
COMPARISON = "CSD comparison: RSI voxel < csd"
H4B = "H4b: RSI path not worse than csd (margin 0.05)"
# name of a test in the tables of notebook 09: name here
NOTEBOOK = {
    "confirmatory_tests.csv": {("recovery of ACC > recovery of RSI, voxel-only network", ""): (H2, "P1-P3")}
    | {(f"RSI path > voxel-only, {p}", ""): (H3, p) for p in CORE},
    "csd_comparison_tests.csv": {("RSI voxel-only < classical CSD", p): (COMPARISON, p) for p in CORE}
    | {("RSI path not worse than classical CSD", p): (H4B, p) for p in CORE},
}
test = partial(stats.paired_test, n_boot=N_BOOT)


def row(part, null, n_train, protocol, name, result):
    return dict(part=part, null=null, n_train=n_train, protocol=protocol, test=name) | result


def core_scores(run):
    """CSD and FODRefine on P1 to P3."""
    table = pd.concat([read_scores(run, "protocols.csv"), read_scores(run, "learned.csv")])
    return table[table.variant.isin(["csd", "path", "voxel"]) & table.protocol.isin(CORE)]


def with_severity(table, column, reference):
    """Scores on all 12 protocols; severity is the median RSI loss of CSD in the other subjects."""
    scores = seed_means(table[table.variant.isin(["csd", "csd+retrack", "path", "voxel"])], column)
    lost = scores.index.get_level_values("sid").map(reference).to_numpy() - scores.csd
    by_protocol = {protocol: values.droplevel("protocol") for protocol, values in lost.groupby(level="protocol")}
    scores["severity"] = [by_protocol[protocol].drop(sid).median() for sid, protocol in scores.index]
    return scores


def severity_correlation(scores, variant):
    """Spearman correlation of severity and RSI gain over the protocols of each subject."""
    gains = pd.DataFrame({"severity": scores.severity, "gain": scores[variant] - scores.csd}).dropna()
    subjects = gains.groupby(level="sid")
    return pd.Series(
        {sid: spearmanr(g.severity, g.gain)[0] if len(g) >= 4 else np.nan for sid, g in subjects}, dtype=float
    )


def severity_tests(scores):
    """H4a for FODRefine, and against CSD tracked a second time."""
    control = severity_correlation(scores, "csd+retrack")
    for variant in ("path", "voxel"):
        rho = severity_correlation(scores, variant)
        yield variant, test(rho, alternative="greater"), test(rho, control.reindex(rho.index), "greater")


def hypothesis_tests(n_train, reference):
    core = core_scores(RUNS[n_train])
    table = pd.concat([core, read_scores(RUNS[n_train], "degradation.csv")])
    acc = seed_means(core, "acc")
    for null, column in NULLS.items():
        add = partial(row, "hypothesis tests", null, n_train)
        rsi = seed_means(core, column)
        shares = recovery(acc, rsi, reference[column], "voxel").groupby(level="sid").median()
        yield add("P1-P3", H2, test(shares.acc, shares.rsi, "greater"))
        for protocol in CORE:
            scores = rsi.xs(protocol, level="protocol")
            yield add(protocol, H3, test(scores.path, scores.voxel, "greater"))
            yield add(protocol, COMPARISON, test(scores.voxel, scores.csd, "less"))
        scores, family = with_severity(table, column, reference[column]), []
        for variant, positive, above_control in severity_tests(scores):
            family.append(("all 12", f"H4a: severity-gain rho > 0, {variant}", positive))
            family.append(("all 12", f"H4a control: rho of {variant} > rho of retrack control", above_control))
        for protocol in CORE + SWEEPS:
            one = scores.xs(protocol, level="protocol")
            family.append((protocol, H4B, test(one.path, one.csd, "greater", shift=MARGIN)))
        adjusted = stats.correct([result["p"] for _, _, result in family])
        for (protocol, name, result), p_holm in zip(family, adjusted):
            yield add(protocol, name, result | dict(p_holm=p_holm))


def other_map_tests():
    """Gain of FODRefine-path on P3 with a group-average and an atlas map."""
    for n_train in (12, 100):
        table = core_scores(RUNS[n_train])
        for label, column in (("group-average", "template_rsi_ree_all"), ("atlas", "atlas_rsi_ree_all")):
            scores = seed_means(table[table.protocol == "P3"], column)
            name = f"RSI, {label} key: path - csd"
            yield row("parts and keys", "straight-line", n_train, "P3", name, test(scores.path, scores.csd))


def area_pair_tests(reference):
    """Differences to CSD pooled, at the mix of area pairs of CSD, and within each area pair."""
    columns = ["share", *(stem + item for stem in STEM.values() for item in ("all", *PAIRS))]
    share = lambda table: table.assign(share=table["n_V1-V2"] / table[COUNTS].sum(axis=1))

    def differences(name, n_train, protocol, scores, base):
        add = partial(row, "area pairs")
        for null, stem in STEM.items():
            within = pd.concat({pair: scores[stem + pair] - base[stem + pair] for pair in PAIRS}, axis=1)
            pooled, fixed = scores[stem + "all"] - base[stem + "all"], at_fixed_mix(
                within, base[COUNTS].set_axis(PAIRS, axis=1)
            )
            for item, values in {"pooled": pooled, "fixed mix": fixed, **within}.items():
                yield add(null, n_train, protocol, f"{name} - csd, {item}", test(values))
        yield add("", n_train, protocol, f"V1-V2 share, {name}", test(scores.share))

    classical = pd.concat([read_scores(RUNS[12], "protocols.csv"), read_scores(RUNS[12], "degradation.csv")])
    for protocol in CORE + ["D12", "V20", "V25"]:
        base = classical[(classical.method == "csd") & (classical.protocol == protocol)]
        base = share(base.drop_duplicates("sid")).set_index("sid")
        yield row("area pairs", "", "", protocol, "V1-V2 share, csd", test(base.share))
        yield from differences("reference", "", protocol, share(reference).reindex(base.index), base)
        runs = [(12, RUNS[12], ("path",)), (35, RUNS[35], ("path",)), (100, RUNS[100], ("path", "voxel"))]
        if protocol in CORE:
            runs.append((100, FODNET_RUN, ("fodnet",)))
        for n_train, run, variants in runs if protocol in CORE + ["D12"] else ():
            learned = read_scores(run, "learned.csv" if protocol in CORE else "degradation.csv")
            for variant in variants:
                scores = share(learned[(learned.variant == variant) & (learned.protocol == protocol)])
                scores = scores.groupby("sid")[columns].agg(seed_mean).reindex(base.index)
                yield from differences(variant, n_train, protocol, scores, base)


def add_holm(table):
    """Holm correction on P3 over the area pairs, and within the families of notebook 09.

    In those families, the RSI tests take the p-values of the given null. Tests without a null (ACC, path error,
    the axes of H1) keep theirs.
    """
    family = (table.part == "area pairs") & (table.protocol == "P3") & (table.n_train == 100)
    family &= table.test.str.contains(r" - csd, V\d")
    table.loc[family, "p_holm"] = stats.correct(table.p[family])
    table["p_holm_csd_family"] = np.nan
    tests = table[table.part == "hypothesis tests"]
    place = {key: i for i, key in zip(tests.index, zip(tests.n_train, tests.null, tests.test, tests.protocol))}
    for n_train, run in RUNS.items():
        for null in NULLS:
            for file, names in NOTEBOOK.items():
                notebook = pd.read_csv(run / file)
                protocols = notebook.get("protocol", pd.Series("", notebook.index))
                found = {i: names.get(key) for i, key in zip(notebook.index, zip(notebook.test, protocols))}
                found = {i: place[n_train, null, *name] for i, name in found.items() if name}
                notebook.loc[list(found), "p"] = table.p[list(found.values())].to_numpy()
                adjusted = stats.correct(notebook.p)
                for i, j in found.items():
                    table.loc[j, "p_holm_csd_family" if table.test[j] == H4B else "p_holm"] = adjusted[i]
    return table


def main():
    reference = read_scores(RUNS[12], "h1_reference.csv").query("method == 'msmt_csd'").set_index("sid")
    rows = [result for n_train in RUNS for result in hypothesis_tests(n_train, reference)]
    table = pd.DataFrame([*rows, *other_map_tests(), *area_pair_tests(reference)])
    write_results(add_holm(table), "geodesic_null.csv")


if __name__ == "__main__":
    main()
