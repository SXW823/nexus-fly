# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the summary tables in results/study3 from raw outputs. Run through: python run.py export
Expects the working folder to contain m0/, m1/, m2/ and m3/ (the layout run.py uses)."""
import csv, json, sys
from pathlib import Path
import numpy as np
import m0, m1, m2, m3

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
r5 = lambda x: round(float(x), 5)


def write(name, head, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    print(name, len(rows))


def ci(d, q=(.025, .975)):
    ix = np.random.default_rng(1).integers(0, len(d), (20000, len(d))); return [r5(x) for x in np.quantile(d[ix].mean(1), q)]


NET = {"thomeo": "compensated", "random": "random"}
PK = list(m1.P0)
params = lambda i: [f"{v:.6g}" for v in m1.params(i).values()]

# M0
z = np.load("m0/m0_main.npz"); acc = z["acc"]; names = [str(x) for x in z["models"]]
lab = {"homog": "homogeneous", "random": "random", "whomeo": "compensated_weights", "thomeo": "compensated_thresholds"}
rows = [[c, lab[n], r5(acc[:, i, j].mean()), *ci(acc[:, i, j])] for j, c in enumerate((10, 1)) for i, n in enumerate(names)]
write("m0_reproduction.csv", ["decision_gain_C", "network", "accuracy", "ci95_low", "ci95_high"], rows)

# M1: weights only, by share of KCs that receive the signal
z = np.load("m1/m1_main.npz"); R = z["R"]; nx = len(m1.X); conds = [(str(a), str(b), float(c)) for a, b, c in z["conds"]]
rows = []
for i, (net, kind, f) in enumerate(conds):
    for j, x in enumerate(m1.X):
        g = lambda k: R[:, i, m1.GRID.index(k) * nx + j]
        rows.append([NET[net], {"swap": "replace_odour_input", "oracle": "oracle", "frozen": "no_recalibration", "add": "extra_input"}[kind], f, int(x), int(x == m1.FULL[net]), r5(g("粗").mean()), *ci(g("粗")), r5(g("粗_直接").mean()), r5(g("旧").mean())])
write("m1_training_curves.csv", ["network", "wiring", "KC_share", "training_amount", "is_full_training", "coarse_accuracy", "ci95_low", "ci95_high", "coarse_accuracy_direct_readout", "old_odour_accuracy"], rows)
rows = []; j = int(np.where(m1.X == m1.FULL["thomeo"])[0][0])
for i in range(50):
    R = np.load(f"m1/rob/{i}.npz")["R"]
    for a, (_, _, f) in enumerate(m1.ROB):
        if f:
            v = R[:, a, j]; ix = np.random.default_rng(1).integers(0, 60, (5000, 60)); c = np.quantile(v[ix].mean(1), [.025, .975])
            rows.append([i, *params(i), f, r5(v.mean()), r5(c[0]), r5(c[1]), "learned" if c[0] > .75 else "not_learned" if c[1] < .75 else "undecided"])
write("m1_robustness.csv", ["set", *PK, "KC_share", "coarse_accuracy", "ci95_low", "ci95_high", "verdict"], rows)

# M2: oracle versus random wiring, each at its own training peak
nx = len(m2.X); R = np.load("m2/m2_main.npz")["R"]; P = json.load(open("m2/peaks.json", encoding="utf-8")); q2 = (.0125, .9875)
kn = {"swap": "random", "info": "information_matched", "match": "share_matched", "oracle": "oracle", "raw": "oracle_mean_difference", "kc": "oracle_KCs_only", "wire": "oracle_channels_only"}
rows, comp = [], []
for a, net in enumerate(m2.NETS):
    for f in m2.FS:
        pk = lambda k: int(np.log2(P[f"{net}|{k}|{f}"]["粗"]))
        v = lambda k, m="粗": R[:, a, m2.CONDS.index((k, f)), m2.GRID.index(m) * nx + pk(k)]
        s = lambda k, m: R[:, a, m2.CONDS.index((k, f)), len(m2.GRID) * nx + m2.SCAL.index(m)]
        rows += [[NET[net], f, n, 2 ** pk(k), r5(v(k).mean()), *ci(v(k), q2), r5(v(k, "旧").mean()), r5(s(k, "人工占比").mean())] for k, n in kn.items()]
        comp += [[NET[net], f, f"{kn[x]} minus {kn[y]}", r5((v(x) - v(y)).mean()), *ci(v(x) - v(y), q2)] for x, y in (("oracle", "swap"), ("match", "swap"), ("info", "swap"), ("oracle", "match"))]
write("m2_wiring_at_peak.csv", ["network", "KC_share", "wiring", "peak_training", "coarse_accuracy", "ci97.5_low", "ci97.5_high", "old_odour_accuracy", "artificial_share_of_KC_input"], rows)
write("m2_comparisons.csv", ["network", "KC_share", "comparison", "difference", "ci97.5_low", "ci97.5_high"], comp)


def cross(G, Gp):
    A = np.arange(len(G)) % 2 == 0; o = np.zeros(len(G))
    for h in (A, ~A): o[~h] = G[~h][:, Gp[h].mean(0).argmax()]
    return o


rows = []
for i in range(50):
    R = np.load(f"m2/rob/{i}.npz")["R"][:, 0]
    for f in m2.FS:
        v = {k: cross(*(R[:, m2.ROB.index((k, f)), :nx],) * 2) for k in ("swap", "oracle", "match", "info")}; c = ci(v["oracle"] - v["swap"], q2); e = ci(v["oracle"] - v["match"], q2)
        rows.append([i, *params(i), f, *(r5(v[k].mean()) for k in v), r5((v["oracle"] - v["swap"]).mean()), *c, "pass" if c[0] > .05 else "fail" if c[1] < .05 else "undecided", int(e[0] > -.05 and e[1] < .05)])
write("m2_robustness.csv", ["set", *PK, "KC_share", "random", "oracle", "share_matched", "information_matched", "oracle_minus_random", "ci97.5_low", "ci97.5_high", "gate", "share_explains_gain"], rows)

# M3: rewiring rules
nx = len(m3.X); R = np.load("m3/m3_main.npz")["R"]; P = json.load(open("m3/peaks.json", encoding="utf-8")); q3 = (.00625, .99375)
kn = {"W": "weights_only", "S0": "S0_random_turnover", "S1": "S1_prune_weak", "S2": "S2_activity_guided", "M1": "share_matched_to_S1", "M2": "share_matched_to_S2", "boost": "strength_matched_above_cap", "oracle": "oracle",
      "S0f": "S0_total_not_fixed", "S1f": "S1_total_not_fixed", "S2f": "S2_total_not_fixed"}
rows, comp = [], []
for a, net in enumerate(m3.NETS):
    for f in m3.FS:
        def v(k, m="粗"):
            t = "细" if m in ("细", "细_边界") else "重训粗" if m == "重训粗" else "粗"
            return R[:, a, m3.MAINC.index((k, f)), m3.GRID.index(m) * nx + int(np.log2(P[f"{net}|{k}|{f}"][t]))]
        s = lambda k, m: R[:, a, m3.MAINC.index((k, f)), len(m3.GRID) * nx + m3.SCAL.index(m)]
        rows += [[NET[net], f, n, int(P[f"{net}|{k}|{f}"]["粗"]), r5(v(k).mean()), *ci(v(k), q3), r5(v(k, "重训粗").mean()), r5(v(k, "细").mean()), r5(v(k, "细_边界").mean()), r5(v(k, "旧").mean()), r5(s(k, "KC总占比").mean()), r5(s(k, "接收KC数").mean())] for k, n in kn.items()]
        for x, y in (("S1", "S0"), ("S1", "W"), ("S2", "S0"), ("S2", "W"), ("S2", "S1"), ("S1", "M1"), ("S2", "M2"), ("oracle", "W")):
            d, e = v(x) - v(y), v(x, "重训粗") - v(y, "重训粗"); comp.append([NET[net], f, f"{kn[x]} minus {kn[y]}", r5(d.mean()), *ci(d, q3), r5(e.mean()), *ci(e, q3)])
write("m3_groups_at_peak.csv", ["network", "KC_share", "group", "peak_training", "coarse_accuracy", "ci98.75_low", "ci98.75_high", "retrained_on_final_wiring", "fine_accuracy", "fine_accuracy_near_boundary", "old_odour_accuracy", "artificial_share_of_KC_input", "KCs_receiving_signal"], rows)
write("m3_comparisons.csv", ["network", "KC_share", "comparison", "difference", "ci98.75_low", "ci98.75_high", "difference_after_retraining", "retrained_ci98.75_low", "retrained_ci98.75_high"], comp)

T = json.load(open("m3/robust.json", encoding="utf-8")); rows = []
for f, t in T.items():
    for i, x in enumerate(t):
        rows.append([i, *params(i), f, *(r5(x["acc"][k]) for k in ("W", "S0", "S1", "S2")), *(z for r in ("S1", "S2") for z in (r5(x[r]["d"]["S0"]), x[r]["k"]["S0"][0], r5(x[r]["d"]["W"]), x[r]["k"]["W"][1])), r5(x["S2-S1"]["d"]), x["S2-S1"]["k"][1]])
write("m3_robustness.csv", ["set", *PK, "KC_share", "weights_only", "S0", "S1", "S2", "S1_minus_S0", "S1_minus_S0_low", "S1_minus_W", "S1_minus_W_high", "S2_minus_S0", "S2_minus_S0_low", "S2_minus_W", "S2_minus_W_high", "S2_minus_S1", "S2_minus_S1_high"], rows)

R = np.load("m3/m3_sens.npz")["R"][:, 0]; cs = [("W", f) for f in m3.FS] + m3.SENS; rows = []
for f in m3.FS:
    G = lambda k, r: R[:, cs.index((k, f) if k == "W" else (k, f, r)), :nx]; w = cross(G("W", 0), G("W", 0))
    for r in (.05, .1, .4):
        for k in ("S0", "S1", "S2"):
            d = cross(G(k, r), G(k, r)) - w; rows.append([f, r, kn[k], r5(d.mean()), *ci(d, q3)])
write("m3_turnover_rate.csv", ["KC_share", "nightly_turnover", "group", "difference_from_weights_only", "ci98.75_low", "ci98.75_high"], rows)
