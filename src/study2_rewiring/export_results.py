"""Write the summary tables in results/study2 from raw outputs. Run through: python run.py export"""
import csv, json, sys
from pathlib import Path
import numpy as np
import rewire
from main import D0

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
r5 = lambda x: round(float(x), 5)
NAME = {"static": "weights_only", "S1": "S1_prune_weak", "S0": "S0_random_turnover", "S1rev": "S1_reversed", "S2": "S2_activity_guided", "oracle": "oracle", "match": "strength_matched"}


def write(name, head, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    print(name, len(rows))


class Score:
    """S = (E_C - E_x)/(E_C - E_I) from per-model dark errors, bootstrap over models."""
    def __init__(s, X, seed):
        s.X, n = X, len(X["dark_C"]); s.ix = np.random.default_rng(seed).integers(0, n, (10000, n))
        s.den = X["dark_C"].mean() - X["dark_I"].mean(); s.bd = s.b("C") - s.b("I")
    def b(s, k): return s.X["dark_" + k][s.ix].mean(1)
    def ci(s, q): return [r5(x) for x in np.percentile(q, [2.5, 97.5])]
    def of(s, k): return [r5((s.X["dark_C"].mean() - s.X["dark_" + k].mean()) / s.den), *s.ci((s.b("C") - s.b(k)) / s.bd)]
    def diff(s, a, c): return [r5((s.X["dark_" + c].mean() - s.X["dark_" + a].mean()) / s.den), *s.ci((s.b(c) - s.b(a)) / s.bd)]


load = lambda f: {k: v for k, v in np.load(f).items()}
CI = ["ci95_low", "ci95_high"]

s = Score(load("wiring_test.npz"), 4)
write("gate_oracle_vs_random.csv", ["connections_per_EPG", "wiring", "S", *CI],
      [[k, n, *s.of(g + str(k))] for k in (1, 2, 4, 8) for g, n in (("rand", "random"), ("Rot", "regular_but_rotated"), ("oracle", "oracle"))])

X = load("rewire_main.npz"); s = Score(X, 6); rows = []
for k in (2, 4, 8):
    for g in rewire.G:
        for t in rewire.AT:
            last = t == 10
            rows.append([k, NAME[g], t, *s.of(f"{g}{k}_{t}"), r5(X[f"vis_{g}{k}_10"].mean()) if last else "", r5(X[f"n_{g}{k}"].mean()) if last else "", r5(X[f"useful_{g}{k}"].mean()) if last else ""])
write("rewiring_original_parameters.csv", ["connections_per_EPG", "group", "round", "S", *CI, "vision_only_error_deg", "connections_replaced", "share_of_inputs_over_60deg_from_bump"], rows)
write("rewiring_comparisons.csv", ["connections_per_EPG", "comparison", "difference_in_S", *CI],
      [[k, f"{NAME[a]} minus {NAME[c]}", *s.diff(f"{a}{k}_10", f"{c}{k}_10")] for k in (2, 4, 8) for a, c in (("S1", "S0"), ("S1", "static"), ("S1", "match"), ("S1", "S1rev"), ("S2", "S1"), ("oracle", "S1"))])

PK = list(D0); rows = []
for f, run in (("rewire_robust.json", "first_20_models"), ("rewire_confirm.json", "confirmation_60_models")):
    for i, r in enumerate(json.load(open(f))):
        for k, v in r["V"].items():
            rows.append([run, i, *(f"{r['P'][p]:.6g}" for p in PK), k, v["RW1"], v["RW2"], v["RW3"], *(r5(v[c][0]) for c in ("S1_S0", "S1_static", "S1_match", "S2_S1"))])
write("rewiring_robustness.csv", ["run", "set", *PK, "connections_per_EPG", "RW1", "RW2", "RW3", "S1_minus_S0", "S1_minus_weights_only", "S1_minus_strength_matched", "S2_minus_S1"], rows)

X = load("review_match.npz"); s = Score(X, 8); lab = {"net": "whole_network_fixed", "epg": "per_EPG_fixed", "dyn": "per_EPG_updated_each_round", "fill": "per_EPG_within_cap"}
write("strength_matching_variants.csv", ["connections_per_EPG", "matching", "respects_synapse_cap", "S_control", *CI, "S1_minus_control", "diff_ci95_low", "diff_ci95_high"],
      [[k, n, "yes" if g == "fill" else "no", *s.of(f"{g}{k}"), *s.diff(f"S1{k}", f"{g}{k}")] for k in (2, 4) for g, n in lab.items()])

s = Score(load("review_flip.npz"), 8); rows = []
gn = {"static": "weights_only", "S0": "S0_random_turnover", "S1": "S1_prune_weak", "S1frz": "S1_then_no_more_rewiring"}
for k in (2, 4):
    for a in (180, 90):
        for g, n in gn.items():
            rows.append([k, a, n, "before", *s.of(f"{'S1' if g == 'S1frz' else g}{k}_pre")])
            rows += [[k, a, n, t, *s.of(f"{g}{k}_{a}_{t}")] for t in (0, 1, 2, 3, 5, 10)]
write("compass_remap_cost.csv", ["connections_per_EPG", "remap_deg", "group", "rounds_after_remap", "S", *CI], rows)
