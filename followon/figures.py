"""Figures for the follow-on report, from summary.json and results.json."""
import os, json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import HERE, KINDS, SIZES, rows, ev, best, BY, FLAT, posterior
from ctl.engine import GP, name

S = json.load(open(os.path.join(HERE, "summary.json")))
BLUE, ORANGE, AQUA, INK, MUTE = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
LAB = dict(LIN="Linear", RBF="RBF", PER="Periodic", RBFPER="RBF + Periodic", MIXED="Mixed", flat="None (uninformed)")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#aaaaaa", "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                     "legend.frameon": False, "axes.titlesize": 10.5})


def save(f, n):
    f.savefig(os.path.join(HERE, "figures", n + ".pdf"), bbox_inches="tight"); plt.close(f)


def bug():
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    from study import draw
    x, y = draw("PER", 40, np.random.default_rng([2, 40, 1]), .3)
    xs = np.linspace(-1, 1, 500)
    for a, nz, t in ((ax[0], False, "Without a noise term"), (ax[1], True, "With a noise term")):
        g = GP(BY["PER"], x, y, noise=nz); g.fit()
        m, v = g.predict(xs)
        a.fill_between(xs, m - 2 * v**.5, m + 2 * v**.5, color=BLUE, alpha=.18, lw=0)
        a.plot(xs, m, color=BLUE, lw=1.4); a.plot(x, y, ".", color=INK, ms=4)
        a.set_title(t); a.set_ylim(-3.4, 3.4); a.set_xlabel("x"); a.grid(False)
    a, w = ax[2], .36
    for j, (q, c) in enumerate((("without", ORANGE), ("with", BLUE))):
        v = [100 * S["noise"][k][q]["bic"] for k in KINDS]
        b = a.bar(np.arange(4) + (j - .5) * (w + .03), v, w, color=c, label=q.capitalize() + " noise term")
        a.bar_label(b, fmt="%.0f", fontsize=8, color=INK)
    a.set_xticks(range(4), ["Linear", "RBF", "Periodic", "RBF +\nPeriodic"], fontsize=8.5); a.set_ylim(0, 118)
    a.grid(axis="x", visible=False); a.set_title("Correct structure found (%)")
    a.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, handlelength=1, columnspacing=1)
    f.tight_layout(); save(f, "bug")


def curves():
    f, ax = plt.subplots(1, 4, figsize=(7.2, 2.35), sharey=True)
    for a, k in zip(ax, KINDS):
        for q, c, m, l in (("flat", ORANGE, "s", "Uninformed prior"), ("own", AQUA, "^", "Prior from equally short series"),
                           ("rich", BLUE, "o", "Prior from longer series (N = 80)")):
            a.plot(range(4), 100 * np.array(S["curve"][k][q]), color=c, marker=m, ms=5, lw=1.8, label=l,
                   mec="white", mew=.6, clip_on=False)
        a.set_xticks(range(4), SIZES); a.set_title(LAB[k]); a.set_ylim(0, 100); a.set_xlabel("Points, N")
    ax[0].set_ylabel("Correct structure (%)")
    f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, -.09), fontsize=8.5)
    f.tight_layout(); save(f, "curves")


def heat():
    f, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
    R = ["flat"] + KINDS + ["MIXED"]
    for a, n in zip(ax, (20, 80)):
        M = 100 * np.array([[S[f"mismatch{n}"][r][k] for k in KINDS] for r in R])
        a.imshow(M, cmap=cm, vmin=0, vmax=100, aspect="auto"); a.grid(False)
        for i in range(6):
            for j in range(4):
                a.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > 55 else INK)
        a.set_xticks(range(4), ["Linear", "RBF", "Periodic", "RBF + Per."], fontsize=8.5); a.set_yticks(range(6), [LAB[r] for r in R])
        a.set_title(f"N = {n}"); a.set_xlabel("True structure of the new series")
        a.set_xticks(np.arange(-.5, 4), minor=True); a.set_yticks(np.arange(-.5, 6), minor=True)
        a.grid(which="minor", color="white", lw=2); a.tick_params(which="both", length=0)
        for s in a.spines.values(): s.set_visible(False)
    ax[0].set_ylabel("Corpus the prior was learned from")
    f.tight_layout(); save(f, "heat")


def csweep():
    f, a = plt.subplots(figsize=(5.4, 2.6))
    x = range(len(S["c_grid"]))
    for k, c, m in zip(KINDS, (ORANGE, BLUE, AQUA, "#6a4ce2"), "s o ^ D".split()):
        a.plot(x, 100 * np.array(S["c"][k]), color=c, marker=m, ms=5, lw=1.8, label=LAB[k], mec="white", mew=.6)
    a.set_xticks(x, [f"$10^{{{int(round(np.log10(v)))}}}$" for v in S["c_grid"]]); a.set_ylim(0, 105)
    a.set_xlabel("Pseudo-count c (small = trust the corpus, large = ignore it)"); a.set_ylabel("Correct structure (%)")
    a.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1, .5)); save(f, "csweep")


def pred():
    f, a = plt.subplots(figsize=(5.6, 1.9))
    I = [("Learned prior − uninformed prior\n(single best model each)", "informed_vs_flat"),
         ("Averaging − single best model\n(uninformed prior)", "avg_vs_map_flat"),
         ("Averaging − single best model\n(learned prior)", "avg_vs_map_informed")]
    for i, (l, q) in enumerate(I[::-1]):
        m, lo, hi = S["pred"][q]
        a.plot([lo, hi], [i, i], color=BLUE, lw=2); a.plot(m, i, "o", color=BLUE, ms=7, mec="white")
        a.text(hi, i + .16, f"{m:+.3f}", fontsize=8.5, ha="right")
    a.axvline(0, color=MUTE, lw=1); a.set_yticks(range(3), [i[0] for i in I[::-1]], fontsize=8.5); a.set_ylim(-.5, 2.6)
    a.grid(axis="y", visible=False); a.set_xlabel("Gain in held-out log predictive density per point (right is better)")
    save(f, "pred")


if __name__ == "__main__":
    for q in (bug, curves, heat, csweep, pred): q()
