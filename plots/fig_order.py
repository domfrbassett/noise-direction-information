"""Spherical-harmonic order of the observer's cue field: held-out prediction error, and thresholds from the Fisher
matrix and from the exact d' = 1 contour, medians over the 34 listeners' heads (observer/order_sweep.py).
Usage: python -m plots.fig_order
"""
import matplotlib.ticker as mticker
import numpy as np

from dirinfo import paths
from plots import style
from plots.style import GRID, INK, MUTED, plt

style.use()
COLOURS = [style.BLUE, style.ORANGE, style.GREEN, style.YELLOW]


def quad(d, i, k):
    """Threshold along u1 (k = 0) or u2 (k = 1) from the Fisher matrix at direction i, per order."""
    return d["g"][:, i, k, k] ** -0.5


def exact(d, i, k):
    """Exact threshold along +-u1 (k = 0) or +-u2 (k = 1), mean of the two senses, per order."""
    e = d["exact"][:, i]
    return np.nanmean(e[:, 2 * k:2 * k + 2], 1)


def main():
    D = [np.load(f) for f in sorted(paths.results("order_sweep").glob("P*.npz"))]
    orders, azel = D[0]["orders"], D[0]["azel"]

    def idx(a, e):
        return int(np.where((azel[:, 0] == a) & (azel[:, 1] == e))[0][0])

    cases = [("front, azimuth", idx(0, 0), 0), ("front, elevation", idx(0, 0), 1),
             ("90° azimuth, azimuth", idx(90, 0), 0), ("front 45°, elevation", idx(0, 45), 1)]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
    ax = axs[0]
    for d in D:
        ax.plot(orders, d["cv_rms"], color=MUTED, lw=1, alpha=0.6)
    ax.plot(orders, np.median([d["cv_rms"] for d in D], 0), color=INK, lw=2, marker="o", ms=4, label="median")
    ax.set_title("held-out prediction error of measured cues\n(rms $d'$ between measured and fitted cue vector)",
                 loc="left")
    ax.set_xlabel("SH order")
    ax.set_ylabel("rms $d'$")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    for ax, fn, title in ((axs[1], quad, "Fisher-metric (quadratic) threshold"),
                          (axs[2], exact, "exact $d'=1$ threshold")):
        for (name, i, k), c in zip(cases, COLOURS):
            ax.plot(orders, np.median([fn(d, i, k) for d in D], 0), color=c, lw=2, marker="o", ms=4, label=name)
        ax.set_yscale("log")
        ax.set_yticks([2, 3, 4, 6, 10, 20])
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("SH order")
        ax.set_ylabel("threshold (°)")
        ax.grid(color=GRID, lw=0.6)
        ax.set_title(title + f"\nmedian over {len(D)} listeners", loc="left")
    axs[1].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axs:
        style.despine(ax)
    fig.suptitle("Spherical-harmonic order of the observer cue field (PGE, each listener’s fitted noise): "
                 "fit quality and thresholds", x=0.01, ha="left", fontsize=10.5)
    fig.savefig(paths.figure("order_sweep.png"), dpi=200)
    print("orders", orders)
    print("cv median", np.round(np.median([d["cv_rms"] for d in D], 0), 3))
    for name, i, k in cases:
        print(name, "quad", np.round(np.median([quad(d, i, k) for d in D], 0), 2),
              "\n   exact", np.round(np.median([exact(d, i, k) for d in D], 0), 2))


if __name__ == "__main__":
    main()
