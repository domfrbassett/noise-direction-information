"""Thresholds at d'=1 against direction: ear signals and cues (lines, six heads of stage 2), auditory nerve with the
token unknown (front and 90 deg azimuth, six heads) and listeners converted to d'=1 (markers by study).
Usage: python -m plots.fig_stages
Output: figures/stages_directions.pdf
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dirinfo import matrices, paths  # noqa: E402
from stages.stage2_filters import HEADS  # noqa: E402

INK, INK2, GRID = "#1f1f1e", "#5e5d59", "#e4e3df"
COL = {"ear signals": "#2a78d6", "nerve": "#eb6834", "cues": "#8a5cc2", "listeners": "#1f1f1e"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["LM Roman 10"], "mathtext.fontset": "cm",
                     "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
HAZ = np.arange(0, 91, 15)
MEL = np.arange(-30, 61, 15)
# listeners at d'=1: (direction deg, threshold deg, study marker)
LIS_AZ = [(0, 0.97 / 1.16, "o", "P"), (0, 1.6 / 1.16, "s", "G"), (0, 1.5 / 0.771, "^", "S-H"),
          (90, 1.5 * 4.8 / 0.771, "^", "S-H")]
LIS_EL = [(0, 3.65 / 1.16, "o", "P"), (0, 6.5 / 1.16, "s", "G")]


def thr(J, u):
    return np.degrees(np.einsum("...i,...ij,...j->...", u, J, u) ** -0.5)


def main():
    d = matrices.load()
    heads = [int(h) for h in d["heads"]]
    hi = [heads.index(h) for h in HEADS]
    az, el = d["az"], d["el"]

    def ix(a, e):
        return int(np.where((az == a) & (el == e))[0][0])

    ex, ey = np.array([1.0, 0]), np.array([0, 1.0])
    curves = {}
    for name, J in (("ear signals", d["J1"][hi]), ("cues", d["G"][hi].sum(2))):
        curves[name] = (np.median([[thr(J[k, ix(a, 0)], ex) for a in HAZ] for k in range(len(hi))], 0),
                        np.median([[thr(J[k, ix(0, e)], ey) for e in MEL] for k in range(len(hi))], 0))
    s2 = json.loads(paths.results("stage2_heads.json").read_text())["summary"]
    nerve_az = [(0, s2["front_az"]["rate_and_timing"]["median"]), (90, s2["side_az"]["rate_and_timing"]["median"])]
    nerve_el = [(0, s2["front_el"]["rate_and_timing"]["median"])]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, x, k, xl, title, nv, lis in (
            (axs[0], HAZ, 0, "azimuth (deg), elevation 0", "(a) azimuth threshold, horizontal plane", nerve_az, LIS_AZ),
            (axs[1], MEL, 1, "elevation (deg), azimuth 0", "(b) elevation threshold, median plane", nerve_el, LIS_EL)):
        for name in ("ear signals", "cues"):
            ax.plot(x, curves[name][k], "-o", color=COL[name], lw=1.6, ms=3.5, mec="white", mew=0.7, label=name)
        ax.plot(*zip(*nv), "D", color=COL["nerve"], ms=5.5, mec="white", mew=0.7, label="nerve (rate and timing)",
                ls="none")
        for (xx, yy, m, lab) in lis:
            ax.plot(xx + 1.5, yy, m, color=COL["listeners"], ms=5, mfc="none", mew=1.0, ls="none")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xlabel(xl)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("threshold at $d'=1$ (deg)")
    h, l = axs[0].get_legend_handles_labels()
    for m, lab in (("o", "listeners: P"), ("s", "listeners: G"), ("^", "listeners: S-H")):
        h.append(plt.Line2D([], [], marker=m, color=INK, mfc="none", ls="none", ms=5)); l.append(lab)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.savefig(paths.figure("stages_directions.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
