"""Draw the figures of the paper from the tables in results/. Usage: python paper/make_paper_figures.py"""
import csv, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent; RES = Path(os.environ.get("RESULTS", HERE.parent / "results")); FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
INK, GREY, LIGHT = "#1a1a1a", "#7a7a7a", "#c9c9c9"
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#8E5EA2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8, "savefig.dpi": 220, "pdf.fonttype": 42})


def rows(path, **m):
    with open(RES / path, encoding="utf-8") as f: return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in m.items())]


def save(fig, name):
    for e in ("png", "pdf"): fig.savefig(FIG / f"{name}.{e}", bbox_inches="tight", facecolor="white", metadata={"CreationDate": None} if e == "pdf" else None)
    plt.close(fig); print(name)


def letter(ax, s, x=-.16, y=1.08): ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=11, va="top")


def curve(ax, x, q, c, y, lo, hi, label, ls="-", marker="o"):
    g = lambda k: np.array([float(r[k]) for r in q])
    ax.fill_between(x, g(lo), g(hi), color=c, alpha=.15, lw=0); ax.plot(x, g(y), color=c, ls=ls, marker=marker, ms=4.5, lw=1.5, label=label)


def dots(ax, x, y, lo, hi, c, **k): ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="o", ms=5, color=c, lw=1.5, capsize=0, **k)


# Figure 1: the two circuits and the rewiring rules
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw={"wspace": .1})
for ax in axs: ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal"); ax.axis("off")
arrow = lambda ax, a, b, c, lw=1.2, st="-|>", ls="-", z=1: ax.add_patch(FancyArrowPatch(a, b, arrowstyle=st, color=c, lw=lw, ls=ls, mutation_scale=8, shrinkA=0, shrinkB=0, zorder=z))
ax = axs[0]; letter(ax, "A", 0, 1.06); ax.text(1.1, 10.3, "Compass circuit", fontweight="bold", va="center")
T = np.linspace(0, 2 * np.pi, 17)[:-1] + np.pi / 2; act = np.exp(2.5 * (np.cos(T - np.pi / 2) - 1))
for t, a in zip(T, act): ax.add_patch(Circle((5 + 2.1 * np.cos(t), 6.6 + 2.1 * np.sin(t)), .36, fc=plt.cm.Greys(.05 + .8 * a), ec=INK, lw=.7))
ax.text(5, 6.6, "EPG ring\n(heading)", ha="center", va="center", fontsize=7)
for x0, c, n in ((1.0, GREY, "Visual ER"), (6.4, BLUE, "Virtual compass ER")):
    for i in range(5): ax.add_patch(Circle((x0 + .2 + i * .58, 1.75), .23, fc=c, ec="none"))
    ax.text(x0 + 1.36, .75, n, ha="center", va="center", fontsize=7, color=c)
arrow(ax, (2.4, 2.15), (3.75, 4.35), GREY, st="|-|,widthA=0,widthB=.25"); arrow(ax, (7.7, 2.15), (6.25, 4.35), BLUE, st="|-|,widthA=0,widthB=.25")
ax.text(5, 3.05, "plastic\ninhibition", ha="center", va="center", fontsize=6.5, color=INK)
ax = axs[1]; letter(ax, "B", 0, 1.06); ax.text(1.0, 10.3, "Mushroom body", fontweight="bold", va="center")
yo = [9.0, 8.2, 7.4, 6.6, 5.8]; ym = [3.7, 2.9, 2.1, 1.3]; yk = np.linspace(9.0, 1.3, 9); rg = np.random.default_rng(4)
for i, y in enumerate(yk):
    for j in rg.choice(5, 2, replace=False): arrow(ax, (1.75, yo[j]), (4.75, y), LIGHT, .7, "-")
for i, j in ((6, 0), (3, 2)): arrow(ax, (1.75, ym[j]), (4.75, yk[i]), BLUE, 1.3, "-", z=2)
for y in yo: ax.add_patch(Circle((1.5, y), .27, fc=GREY, ec="none"))
for y in ym: ax.add_patch(Circle((1.5, y), .27, fc=BLUE, ec="none"))
for i, y in enumerate(yk): ax.add_patch(Circle((5, y), .27, fc="white" if i not in (3, 6) else "#cfe3f1", ec=INK, lw=.8, zorder=3))
for y, n in ((7.0, "approach"), (3.3, "avoid")):
    for k in yk: arrow(ax, (5.27, k), (8.3, y), "#e3c3ae", .6, "-")
    ax.add_patch(Circle((8.55, y), .4, fc=ORANGE, ec="none", zorder=3)); ax.text(8.55, y - .85, n, ha="center", fontsize=6.5)
ax.text(.75, 7.4, "24 odour inputs", rotation=90, ha="center", va="center", fontsize=7, color=GREY); ax.text(.75, 2.5, "4 field inputs", rotation=90, ha="center", va="center", fontsize=7, color=BLUE)
ax.text(3.1, .1, "rewired", ha="center", fontsize=6.5, color=BLUE); ax.text(5, 9.55, "2,000 KCs", ha="center", fontsize=6.5); ax.text(7.2, .1, "plastic weights", ha="center", fontsize=6.5, color=ORANGE)
ax = axs[2]; letter(ax, "C", 0, 1.06); ax.text(1.0, 10.3, "Rewiring at fixed number", fontweight="bold", va="center")
for k, (n, a, b) in enumerate((("S0", "remove at random", "regrow at random"), ("S1", "remove weak or\nrarely co-active", "regrow at random"), ("S2", "as S1", "regrow by activity"))):
    y = 7.9 - 2.75 * k
    ax.text(.55, y, n, fontweight="bold", va="center", color=(GREY, BLUE, PURPLE)[k])
    for j, (lw, st) in enumerate(((2.4, "-"), (1.9, "-"), (.8, (0, (2, 1.5))))):
        yy = y + .65 - .65 * j; lw = 1.7 if k == 0 else lw
        ax.plot([1.7, 3.0], [yy, yy], color=LIGHT if j == 2 else INK, lw=lw if j < 2 else 1.2, ls=st, solid_capstyle="round")
    ax.text(3.35, y + .45, a, va="center", fontsize=6.5); ax.text(3.35, y - .65, "→ " + b, va="center", fontsize=6.5, color=(GREY, BLUE, PURPLE)[k])
save(fig, "fig1_models")

# Figure 2: weight learning in the compass circuit
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": .32}); ks = ["32", "16", "8", "4", "2", "1"]; T = {(r["connections_per_EPG"], r["strength"]): r for r in rows("study1/stage2_density.csv")}
ax = axs[0]
for v, c, n, m in (("compensated", ORANGE, "total strength constant", "s"), ("fixed", BLUE, "strength per synapse fixed", "o")): curve(ax, range(6), [T.get((k, v), T["32", "fixed"]) for k in ks], c, "S", "S_ci95_low", "S_ci95_high", n, marker=m)
ax.axhline(.5, color=GREY, lw=.8, ls="--"); ax.set(xticks=range(6), xticklabels=ks, ylim=(0, 1.05), xlabel="Compass connections per EPG neuron", ylabel="Score S"); ax.legend(frameon=False, loc="lower left"); letter(ax, "A")
ax = axs[1]; L = rows("study1/learning_and_forgetting_curve.csv")
for (ph, n), c, m in zip(sorted({(r["phase"], r["phase"]) for r in L}, reverse=True), (GREEN, PURPLE), "os"):
    q = sorted([r for r in L if r["phase"] == ph], key=lambda r: float(r["simulated_seconds"])); ax.plot([float(r["simulated_seconds"]) for r in q], [float(r["S"]) for r in q], color=c, marker=m, ms=4.5, lw=1.5, label={"pairing": "pairing (learning)", "silence": "silence (forgetting)"}[ph])
ax.axhline(.5, color=GREY, lw=.8, ls="--"); ax.set(xlabel="Simulated time (s)", ylabel="Score S", ylim=(-.05, 1.05)); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .68)); letter(ax, "B")
save(fig, "fig2_compass_weights")

# Figure 3: rewiring in the compass circuit
G2 = [("weights_only", "Weights only"), ("S0_random_turnover", "S0 random turnover"), ("S1_prune_weak", "S1 remove weak"), ("S2_activity_guided", "S2 activity-guided"), ("strength_matched", "Strength-matched"), ("oracle", "Oracle wiring")]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"wspace": .38, "width_ratios": [1.15, 1, 1]}); ax = axs[0]
for k, c, d in (("2", BLUE, -.14), ("4", ORANGE, .14)):
    T = {r["group"]: r for r in rows("study2/rewiring_original_parameters.csv", connections_per_EPG=k, round="10")}
    for i, (g, _) in enumerate(G2): dots(ax, *(float(T[g][q]) for q in ("S",)), i + d, float(T[g]["ci95_low"]), float(T[g]["ci95_high"]), c, label=f"{k} per EPG" if not i else None)
ax.set(yticks=range(6), yticklabels=[n for _, n in G2], xlim=(.28, .86), xlabel="Score S after 10 rounds"); ax.invert_yaxis(); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.08, 1.04), handletextpad=.1); letter(ax, "A", -.62)
for ax, k, s in zip(axs[1:], ("2", "4"), "BC"):
    for g, c, n, m in (("weights_only", GREY, "weights only", "s"), ("S1_prune_weak", BLUE, "S1", "o")):
        q = [r for r in rows("study2/compass_remap_cost.csv", connections_per_EPG=k, remap_deg="180", group=g) if r["rounds_after_remap"] != "0"]; curve(ax, range(len(q)), q, c, "S", "ci95_low", "ci95_high", n, marker=m)
    ax.axvline(.5, color=INK, lw=.8, ls=":"); ax.set(xticks=range(6), xticklabels=["pre", "1", "2", "3", "5", "10"], ylim=(-.15, .8), xlabel="Rounds after 180° remap", ylabel="Score S" if s == "B" else "", title=f"{k} connections per EPG"); ax.legend(frameon=False, loc="lower right"); letter(ax, s, -.2)
save(fig, "fig3_compass_rewiring")

# Figure 4: weights only and wiring references in the mushroom body
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": .62}); ax = axs[0]; T = [r for r in rows("study3/m1_training_curves.csv", wiring="replace_odour_input", is_full_training="1") if r["KC_share"] != "0.0"]
for net, c, n, m in (("compensated", BLUE, "compensated network", "o"), ("random", GREY, "random network", "s")): curve(ax, range(5), [r for r in T if r["network"] == net], c, "coarse_accuracy", "ci95_low", "ci95_high", n, marker=m)
ax.axhline(.75, color=GREY, lw=.8, ls="--"); ax.set(xticks=range(5), xticklabels=["1%", "3%", "8%", "15%", "30%"], ylim=(.48, 1.02), xlabel="KCs that receive the field signal", ylabel="Accuracy"); ax.legend(frameon=False, loc="upper left"); letter(ax, "A")
ax = axs[1]; K = [("random", "Random"), ("information_matched", "Information-matched"), ("share_matched", "Share-matched"), ("oracle", "Oracle")]
for f, c, d in (("0.03", BLUE, -.12), ("0.08", ORANGE, .12)):
    T = {r["wiring"]: r for r in rows("study3/m2_wiring_at_peak.csv", network="compensated", KC_share=f)}
    for i, (g, _) in enumerate(K): dots(ax, float(T[g]["coarse_accuracy"]), i + d, float(T[g]["ci97.5_low"]), float(T[g]["ci97.5_high"]), c, label=f"{float(f):.0%} of KCs" if not i else None)
ax.set(yticks=range(4), yticklabels=[n for _, n in K], xlim=(.6, .95), xlabel="Accuracy at each group's peak"); ax.invert_yaxis(); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.02, .0), handletextpad=.1); letter(ax, "B", -.5)
save(fig, "fig4_mushroom_weights")

# Figure 5: rewiring in the mushroom body
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"wspace": .3, "width_ratios": [1, 1, 1.05]}); G3 = [("weights_only", "Weights only"), ("S0_random_turnover", "S0 random turnover"), ("S1_prune_weak", "S1 remove rarely\nco-active"), ("S2_activity_guided", "S2 activity-guided"), ("oracle", "Oracle wiring")]
for ax, f, s in zip(axs, ("0.03", "0.08"), "AB"):
    T = {r["group"]: r for r in rows("study3/m3_groups_at_peak.csv", network="compensated", KC_share=f)}
    for i, (g, _) in enumerate(G3):
        r = T[g]; ax.plot(float(r["retrained_on_final_wiring"]), i + .17, "o", ms=5, mfc="white", mec=ORANGE, mew=1.3, label="retrained on final wiring" if not i else None)
        dots(ax, float(r["coarse_accuracy"]), i - .1, float(r["ci98.75_low"]), float(r["ci98.75_high"]), BLUE, label="learning while rewiring" if not i else None)
    ax.set(yticks=range(5), yticklabels=[n for _, n in G3] if s == "A" else [], xlabel="Accuracy", title=f"{float(f):.0%} of KCs", xlim=((.54, .77) if s == "A" else (.63, .93))); ax.invert_yaxis(); letter(ax, s, -.62 if s == "A" else -.08)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.36, -.14))
ax = axs[2]; x = [5, 10, 20, 40]; M = {(r["KC_share"], r["comparison"]): r for r in rows("study3/m3_comparisons.csv", network="compensated")}
for g, c, m in (("S0_random_turnover", GREY, "s"), ("S1_prune_weak", BLUE, "o"), ("S2_activity_guided", PURPLE, "^")):
    t = {float(r["nightly_turnover"]) * 100: float(r["difference_from_weights_only"]) for r in rows("study3/m3_turnover_rate.csv", KC_share="0.08", group=g)}
    T = {r["group"]: float(r["coarse_accuracy"]) for r in rows("study3/m3_groups_at_peak.csv", network="compensated", KC_share="0.08")}; t[20.] = T[g] - T["weights_only"]
    ax.plot(x, [t[float(i)] for i in x], color=c, marker=m, ms=4.5, lw=1.5, label=g[:2])
ax.axhline(0, color=INK, lw=.8); ax.set(xscale="log", xticks=x, xticklabels=[f"{i}%" for i in x], xlabel="Field connections moved per night", ylabel="Accuracy − weights only", title="8% of KCs"); ax.minorticks_off(); ax.legend(frameon=False, loc="lower left"); letter(ax, "C", -.34)
fig.subplots_adjust(wspace=.42); save(fig, "fig5_mushroom_rewiring")

# Figure 6: S1 minus weights only in every parameter set
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"wspace": .3}); rg = np.random.default_rng(0)
A = [[float(r["S1_minus_weights_only"]) for r in rows("study2/rewiring_robustness.csv", connections_per_EPG=k) if not r["run"].startswith("first")] for k in ("2", "4")]
B = [[float(r["S1_minus_W"]) for r in rows("study3/m3_robustness.csv", KC_share=f)] for f in ("0.03", "0.08")]
for ax, D, n, c, yl, s in ((axs[0], A, ("2 per EPG", "4 per EPG"), BLUE, "S1 − weights only (score S)", "A"), (axs[1], B, ("3% of KCs", "8% of KCs"), ORANGE, "S1 − weights only (accuracy)", "B")):
    for i, d in enumerate(D): assert len(d) == 50; ax.plot(i + rg.uniform(-.13, .13, 50), d, "o", ms=3.5, color=c, alpha=.55, mec="none"); ax.plot([i - .25, i + .25], [np.median(d)] * 2, color=INK, lw=1.6)
    ax.axhline(0, color=INK, lw=.8); ax.axhline(.05, color=GREY, lw=.8, ls="--"); ax.set(xticks=(0, 1), xticklabels=n, xlim=(-.5, 1.5), ylabel=yl, title=("Compass circuit", "Mushroom body")[s == "B"]); letter(ax, s, -.2)
    print(s, [(round(min(d), 3), round(float(np.median(d)), 3), round(max(d), 3)) for d in D])
save(fig, "fig6_robustness")
