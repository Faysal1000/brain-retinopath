"""Group statistics of equal_geometry.py and matched_length.py.

Output: equal_geometry.csv, equal_geometry_finer_groups.csv.
Run: python analyses/equal_geometry_stats.py
"""

from functools import partial

import pandas as pd

from common import N_BOOT, SEPARATE, read_folder, rule_met, seed_mean, without_seed, write_results
from equal_geometry import VARIANTS
from retinopath import stats

KEYS = ["threshold", "second", "protocol", "first"]
LENGTH = {
    "length_straight": "length",
    "length_geodesic": "length",
    "few_straight": "few",
    "few_geodesic": "few",
}
FINER = {"base": "paper", "finer_eccentricity": "eccentricity", "finer_all": "all"}
test = partial(stats.paired_test, n_boot=N_BOOT)


def average_seeds(table):
    return table.assign(first=without_seed(table["first"])).groupby([*KEYS, "sid"]).agg(seed_mean)


def tests(part, scores, columns, family):
    """Every column of every contrast; `columns` is {column: name}, `family` the keys of the Holm correction."""
    rows = []
    for key, group in scores.groupby(level=KEYS):
        labels = dict(part=part) | dict(zip(KEYS, key))
        size = labels["first"][3:].split("_")[0] if labels["first"].startswith("net") else "100"
        for column, name in columns.items():
            if group[column].notna().sum() >= 20:
                overlap = f"{column}_overlap" if f"{column}_overlap" in group else "base_overlap"
                row = labels | dict(n_train=size, measure=name, overlap=group[overlap].median())
                rows.append(row | test(group[column]))
    table = pd.DataFrame(rows)
    table["family"] = table.measure.replace(LENGTH)
    table["p_holm"] = table.groupby(family).p.transform(stats.correct)
    return table


def add_verdicts(table):
    """The decision rule for the gains in RSI at matched length."""
    table["established"] = ""
    for _, group in table[table.family == "length"].groupby(KEYS):
        table.loc[group.index, "established"] = "yes" if rule_met(group.p_holm, group["median"]) else "no"
    return table


def other_tests(equal):
    """Synthetic connections, and CSD tracked a second time."""
    for part, group in equal[equal.part != "methods"].fillna({"protocol": "", "draw": 0}).groupby(["part", "draw"]):
        name = "synthetic" if part == ("synthetic", 1) else f"position, {part[0]}"
        for (first, second, protocol), values in group.groupby(["first", "second", "protocol"]):
            switch = name == "synthetic" and second != "baseline"
            labels = dict(part="synthetic switch" if switch else name, first=first, second=second, protocol=protocol)
            for variant in ("base",) if name == "synthetic" else VARIANTS:
                measure = "geometry" if name == "synthetic" else variant
                overlap = values[f"{variant}_overlap"].median()
                yield labels | dict(measure=measure, overlap=overlap) | test(values[variant])


def main():
    equal, length = read_folder(SEPARATE / "equal_geometry"), read_folder(SEPARATE / "matched_length")
    scores = average_seeds(equal[equal.part == "methods"].drop(columns=["part", "draw"]))
    methods = scores.join(average_seeds(length))
    in_detail = scores[scores.border.notna()]
    parts = {"eccentricity_error": "eccentricity", "angle_error": "angle"}
    family = ["threshold", "second", "measure"]
    tables = [
        add_verdicts(
            tests("methods", methods, {"base": "geometry"} | {c: c for c in LENGTH}, [*KEYS[:2], "family", "n_train"])
        ),
        tests("position", in_detail, {name: name for name in VARIANTS}, family).drop(columns="family"),
        tests("components", in_detail, parts, family).drop(columns=["family", "overlap"]),
        pd.DataFrame(other_tests(equal)),
    ]
    write_results(pd.concat(tables, ignore_index=True), "equal_geometry.csv")
    finer = in_detail.query("threshold == 0.7 and second == 'csd8' and protocol != 'P1'")
    finer = tests("finer groups", finer, FINER, ["measure"]).rename(columns={"measure": "bins"})
    columns = ["part", "family", "threshold", "second", "n_train"]
    write_results(finer.drop(columns=columns), "equal_geometry_finer_groups.csv")


if __name__ == "__main__":
    main()
