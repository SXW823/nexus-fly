"""Draw the figures in results/figures from the CSV tables in results/. Run through: python run.py figures"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent.parent / "results"; FIG = RES / "figures"; FIG.mkdir(exist_ok=True)
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 200, "svg.fonttype": "none"})


def rows(path, **match):
    with open(RES / path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in match.items())]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", facecolor="white", bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig); print(name)


def dot(ax, x, y, lo, hi, color, label=None):
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(x, y, "o", ms=8, color=color, mec="white", mew=1.5, zorder=4, label=label)


def refline(ax, v, text, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(v, color=INK2, lw=1.5, ls=(0, (4, 3)), zorder=2)
    if axis == "y": ax.text(.995, v, text, transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=INK2, fontsize=8)
    else: ax.text(v, 1.0, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=INK2, fontsize=8)


# Study 1: how many connections are enough?
fig, ax = plt.subplots(figsize=(6.4, 3.8)); ks = ["32", "16", "8", "4", "2", "1"]; T = {(r["connections_per_EPG"], r["strength"]): r for r in rows("study1/stage2_density.csv")}
for ver, color, label in (("compensated", ORANGE, "Total strength kept constant"), ("fixed", BLUE, "Strength per synapse fixed")):
    q = [T.get((k, ver), T["32", "fixed"]) for k in ks]; g = lambda c: [float(r[c]) for r in q]
    ax.fill_between(range(6), g("S_ci95_low"), g("S_ci95_high"), color=color, alpha=.12, lw=0)
    ax.plot(range(6), g("S"), color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
    ax.annotate(f"{g('S')[-1]:.2f}", (5, g("S")[-1]), xytext=(9, 0), textcoords="offset points", va="center")
refline(ax, .5, ""); ax.text(0, .485, "criterion for learning, S = 0.5", va="top", color=INK2, fontsize=8)
ax.set(xticks=range(6), xticklabels=ks, ylim=(0, 1.05), xlabel="Compass connections per EPG neuron", ylabel="Score S (0 = mismatched, 1 = ideal)", title="Study 1. Weight learning fails when connections are few and weak")
ax.grid(axis="y", color=GRID, lw=.8); ax.legend(frameon=False, loc="lower left", labelcolor=INK2); save(fig, "study1_connection_density")

# Study 2 and Study 3: all groups
G2 = [("weights_only", "Weights only"), ("S0_random_turnover", "S0 random turnover"), ("S1_prune_weak", "S1 prune weak, regrow at random"), ("S2_activity_guided", "S2 activity-guided"), ("strength_matched", "Strength-matched, no rewiring"), ("oracle", "Oracle wiring (reference)")]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, sharex=True)
for ax, k, v in zip(axs, ("2", "4"), ("45 of 50 sets: robust", "39 of 50 sets: not robust")):
    T = {r["group"]: r for r in rows("study2/rewiring_original_parameters.csv", connections_per_EPG=k, round="10")}
    for i, (g, _) in enumerate(G2):
        r = T[g]; dot(ax, float(r["S"]), i, float(r["ci95_low"]), float(r["ci95_high"]), BLUE if g == "S1_prune_weak" else "#9c9c9c"); ax.text(float(r["ci95_high"]) + .015, i, f"{float(r['S']):.2f}", va="center", fontsize=8)
    ax.set(yticks=range(len(G2)), yticklabels=[n for _, n in G2], xlabel="Score S after 10 rounds", xlim=(.25, .9)); ax.set_title(f"{k} connections per EPG\n", pad=2); ax.text(0, 1.02, f"Preset benefit criterion (S1) met in {v}", transform=ax.transAxes, color=INK2, fontsize=8); ax.grid(axis="x", color=GRID, lw=.8)
axs[0].invert_yaxis(); fig.suptitle("Study 2. Local rewiring helps when connections are few and capped", x=.01, ha="left", fontweight="bold", fontsize=11, y=1.06); save(fig, "study2_rewiring_rules")

G3 = [("weights_only", "Weights only"), ("S0_random_turnover", "S0 random turnover"), ("S1_prune_weak", "S1 prune weak, regrow at random"), ("S2_activity_guided", "S2 activity-guided"), ("oracle", "Oracle wiring (reference)")]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True, sharex=True)
for ax, f in zip(axs, ("0.03", "0.08")):
    T = {r["group"]: r for r in rows("study3/m3_groups_at_peak.csv", network="compensated", KC_share=f)}
    for i, (g, _) in enumerate(G3):
        r = T[g]; x = float(r["coarse_accuracy"])
        ax.plot(float(r["retrained_on_final_wiring"]), i, "o", ms=8, mfc="white", mec=ORANGE, mew=2, zorder=3, label="Retrained on the final wiring" if not i else None)
        dot(ax, x, i, float(r["ci98.75_low"]), float(r["ci98.75_high"]), BLUE, "Learning while rewiring" if not i else None); ax.text(x, i - .24, f"{x:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set(yticks=range(len(G3)), yticklabels=[n for _, n in G3], xlabel="Accuracy, weak vs strong field (0.50 = chance)", xlim=(.5, 1)); ax.set_ylim(len(G3) - .5, -.65); ax.set_title(f"{float(f):.0%} of Kenyon cells receive the signal"); ax.grid(axis="x", color=GRID, lw=.8)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.55, -.12), labelcolor=INK2)
fig.suptitle("Study 3. Ongoing rewiring is worse than weights only", x=.01, ha="left", fontweight="bold", fontsize=11, y=1.03); save(fig, "study3_rewiring_rules")

# Study 3, weights only: how many Kenyon cells are enough?
fig, ax = plt.subplots(figsize=(6.4, 3.6)); T = rows("study3/m1_training_curves.csv", wiring="replace_odour_input", is_full_training="1")
T = [r for r in T if r["KC_share"] != "0.0"]
for net, color, label in (("compensated", BLUE, "Compensated network (main)"), ("random", ORANGE, "Random network (control)")):
    q = [r for r in T if r["network"] == net]; g = lambda c: [float(r[c]) for r in q]
    ax.fill_between(range(5), g("ci95_low"), g("ci95_high"), color=color, alpha=.12, lw=0); ax.plot(range(5), g("coarse_accuracy"), color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
    ax.annotate(f"{g('coarse_accuracy')[-1]:.2f}", (4, g("coarse_accuracy")[-1]), xytext=(9, 0), textcoords="offset points", va="center")
refline(ax, .75, ""); ax.text(0, .756, "criterion for learning, 0.75", va="bottom", color=INK2, fontsize=8)
ax.set(xticks=range(5), xticklabels=["1%", "3%", "8%", "15%", "30%"], ylim=(.48, 1.02), xlabel="Kenyon cells that receive the artificial signal", ylabel="Accuracy (0.50 = chance)", title="Study 3. Weights only: a few cells are not enough"); ax.grid(axis="y", color=GRID, lw=.8); ax.legend(frameon=False, loc="upper left", labelcolor=INK2); save(fig, "study3_weights_only")

# Key comparison: rewiring minus weights only in the two circuits (separate units, separate panels)
fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.5))
C2 = {r["connections_per_EPG"]: r for r in rows("study2/rewiring_comparisons.csv", comparison="S1_prune_weak minus weights_only")}
for i, k in enumerate(("2", "4", "8")):
    r = C2[k]; dot(axs[0], float(r["difference_in_S"]), i, float(r["ci95_low"]), float(r["ci95_high"]), BLUE); axs[0].text(float(r["ci95_high"]) + .008, i, f"{float(r['difference_in_S']):+.2f}", va="center", fontsize=8)
C3 = {r["KC_share"]: r for r in rows("study3/m3_comparisons.csv", network="compensated", comparison="S1_prune_weak minus weights_only")}
for i, f in enumerate(("0.03", "0.08")):
    r = C3[f]; dot(axs[1], float(r["difference"]), i, float(r["ci98.75_low"]), float(r["ci98.75_high"]), BLUE); axs[1].text(float(r["ci98.75_low"]) - .003, i, f"{float(r['difference']):+.3f}", va="center", ha="right", fontsize=8)
axs[0].set(yticks=range(3), yticklabels=["2 per EPG", "4 per EPG", "8 per EPG"], xlim=(-.1, .27), xlabel="Difference in score S"); axs[1].set(yticks=range(2), yticklabels=["3% of KCs", "8% of KCs"], xlim=(-.09, .06), xticks=[-.08, -.04, 0, .04], xlabel="Difference in accuracy")
axs[0].set_title("Compass circuit (Study 2)"); axs[1].set_title("Mushroom body (Study 3)")
for ax, n in zip(axs, (3, 2)): ax.set_ylim(n - .5, -.5); ax.axvline(0, color=INK2, lw=1); ax.grid(axis="x", color=GRID, lw=.8)
fig.suptitle("Same type of rule, opposite outcome: S1 rewiring minus weights only", x=.01, ha="left", fontweight="bold", fontsize=11, y=1.1); fig.subplots_adjust(wspace=.3); save(fig, "rewiring_effect_by_circuit")
