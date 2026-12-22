"""Write the summary tables in results/study1 from raw outputs. Run through: python run.py export"""
import csv, json, sys
from pathlib import Path
import numpy as np
import balance, main, stage2
from common import wrap

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
r5 = lambda x: "" if x is None else round(float(x), 5)


def write(name, head, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    print(name, len(rows))


def boot(x, seed=0, n=10000):
    x = np.asarray(x); return np.percentile(np.random.default_rng(seed).choice(x, (n, len(x))).mean(1), [2.5, 97.5])


# Stage 0: reproduction of the published model, learning switched on (preset procedure)
d = np.load("original_100.npz"); A = d["fig2"]; rows = []
for i, a in enumerate(d["amps"]):
    for j, q in ((0, "heading_error_deg"), (2, "bump_height"), (3, "bump_width_deg")):
        rows.append([f"cue_strength_{a:g}", q, r5(A[:, i, j].mean()), *map(r5, boot(A[:, i, j]))])
X = d["fig5"]; D = lambda a, b: np.degrees(abs(wrap(a - b)))
for lab, v in (("item2_offset_change_cue1", D(X[:, 2], X[:, 1])), ("item2_offset_change_cue2", D(X[:, 5], X[:, 4])),
               ("item5_familiarity_cue1_minus_cue2", D(X[:, 1], X[:, 0]) - D(X[:, 4], X[:, 3]))):
    rows.append([lab, "deg", r5(v.mean()), *map(r5, boot(v))])
c = np.load("cue_shift.npz"); v = np.array([np.polyfit(c["amps"], x[:, 1], 1)[0] for x in c["X"]])
rows.append(["item4_preference_slope_vs_strength", "per unit strength", r5(v.mean()), *map(r5, boot(v))])
write("stage0_reproduction.csv", ["condition", "quantity", "mean", "ci95_low", "ci95_high"], rows)

# Stage 1: all groups at the original parameters, and with random compass tuning
for src, name in (("main.npz", "stage1_groups.csv"), ("enc.npz", "stage1_random_tuning.csv")):
    X = {k: v for k, v in np.load(src).items()}; V, pt, ci, S = main.verdict(X); rows = []
    for k in pt:
        test, cond = k.split("_", 1)
        rows.append([test, cond, r5(pt[k]), *map(r5, ci[k]), *((r5(S[k][0]), *map(r5, S[k][1])) if k in S else ("", "", ""))])
    write(name, ["test", "group_or_condition", "mean", "ci95_low", "ci95_high", "S", "S_ci95_low", "S_ci95_high"], rows)

PK = list(main.D0)
R = json.load(open("robust.json"))
write("stage1_robustness_connected_from_start.csv", ["set", *PK, "H1", "H3", "H4", "S", "following_gain", "forgetting_drop"],
      [[i, *(f"{r['P'][k]:.6g}" for k in PK), r["v"]["H1"], r["v"]["H3"], r["v"]["H4"], r5(r["S"]), r5(r["gain"]), r5(r["forget"])] for i, r in enumerate(R)])

f = np.load("forget_curve.npz"); E = np.load("main.npz"); C, I = E["dark_C"].mean(), E["dark_I"].mean(); rows = []
for ph, t, e in (("pairing", f["ON"], f["on"]), ("silence", f["OFF"], f["off"])):
    rows += [[ph, f"{t[i]:g}", r5(e[:, i].mean()), r5((C - e[:, i].mean()) / (C - I))] for i in range(len(t))]
write("learning_and_forgetting_curve.csv", ["phase", "simulated_seconds", "dark_error_deg", "S"], rows)

# Inhibition balance supplement
X = {k: v for k, v in np.load("balance_main.npz").items()}; rows = []
n = len(X["P0|vis_B"]); ix = np.random.default_rng(1).integers(0, n, (10000, n))
for q in balance.VAR:
    h1, h3, V, pt = balance.judge(X, q[0]); m = lambda k: X[k][ix].mean(1)
    loss = (m(q[0] + "|dark_A") - m("P0|dark_A")) / (m("P0|dark_C") - m("P0|dark_I"))
    rows.append([q[0], h1, h3, V["H4"][0], r5(V["H1"][1]), *map(r5, V["H1"][2]), r5(loss.mean()), *map(r5, np.percentile(loss, [2.5, 97.5])), r5(pt["vis_A"]), r5(pt["vis_B"])])
write("balance_original_parameters.csv", ["treatment", "H1", "H3", "H4", "S", "S_ci95_low", "S_ci95_high", "S_loss_vs_P0", "loss_ci95_low", "loss_ci95_high", "vision_only_error_deg", "group_B_error_deg"], rows)
R = json.load(open("balance_robust.json"))
write("balance_robustness.csv", ["set", *PK, "treatment", "H1", "H3", "both", "S", "silent_fraction"],
      [[i, *(f"{r['P'][k]:.6g}" for k in PK), q[0], r[q[0]]["H1"], r[q[0]]["H3"], int(r[q[0]]["H1"] == "yes" == r[q[0]]["H3"]), r5(r[q[0]]["S"]), r5(r[q[0]]["silent"])] for i, r in enumerate(R) for q in balance.VAR])

# Stage 2: number of compass connections per EPG
X = {k: v for k, v in np.load("stage2_main.npz").items()}; V, T, ci = stage2.judge2(X); rows = []
for K, ver in stage2.CON:
    c = stage2.nm((K, ver)); rows.append([K, {"raw": "fixed", "comp": "compensated"}[ver], r5(T[c][0]), *map(r5, T[c][1]), *(r5(X[f"{c}|dark_{g}"].mean()) for g in "ACI"), r5(X[c + "|vis_A"].mean())])
write("stage2_density.csv", ["connections_per_EPG", "strength", "S", "S_ci95_low", "S_ci95_high", "dark_error_learned", "dark_error_mismatched", "dark_error_ideal", "vision_only_error"], rows)
E = X["raw32|dark_C"].mean(), X["raw32|dark_I"].mean(); R = json.load(open("stage2_opt.json")); rows = []
for c in dict.fromkeys(r["con"] for r in R):
    q = [r for r in R if r["con"] == c]; ix = np.random.default_rng(3).integers(0, len(q), (10000, len(q))); row = [c, len(q), sum(r["converged"] for r in q)]
    for k in ("best", "learned"):
        x = np.array([r[k] for r in q]); row += [r5((E[0] - x.mean()) / (E[0] - E[1])), *map(r5, np.percentile((E[0] - x[ix].mean(1)) / (E[0] - E[1]), [2.5, 97.5]))]
    rows.append(row)
write("stage2_best_possible_weights.csv", ["condition", "models", "converged", "S_best", "best_ci95_low", "best_ci95_high", "S_learned", "learned_ci95_low", "learned_ci95_high"], rows)
R = json.load(open("stage2_robust.json")); cs = [stage2.nm(c) for c in stage2.CON]
write("stage2_robustness.csv", ["set", *PK, "H1", "H3_vs_B", "H4", "H2_fixed", "H2_compensated", "H2_both", *("S_" + c for c in cs)],
      [[i, *(f"{r['P'][k]:.6g}" for k in PK), r["V"]["H1"], r["V"]["H3B"], r["V"]["H4"], r["V"]["raw"][0], r["V"]["comp"][0], r["V"]["H2"], *(r5(r["S"][c]) for c in cs)] for i, r in enumerate(R)])

# Exploratory check: same parameter sets, compass connected from the start or after the visual map exists
log = Path("connection_timing.log")
if log.exists():
    import re
    t = log.read_text(encoding="utf-8"); rows = []
    for name, v in re.findall(r"(stage 1 sets|balance sets) silent fraction:.*?\[([\d. ]+)\]", t):
        v = [float(x) for x in v.split()]; rows += [[name, "from_start", v[0], v[1]], [name, "after_visual_map", v[2], v[3]]]
    m = re.search(r"passed then (\d+) pass with mid-way connection (\d+)", t); n = {"from_start": m[1], "after_visual_map": m[2]}
    write("connection_timing.csv", ["parameter_sets", "compass_connected", "silent_models_at_55s", "silent_models_at_end_of_pairing", "sets_passing_H1_and_H3_of_50"], [[*r, n[r[1]] if r[0] == "stage 1 sets" else ""] for r in rows])
