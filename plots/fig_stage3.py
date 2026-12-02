"""Cue-stage thresholds at d' = 1 over the sphere, from the Fisher matrix (delta 1 deg) and from the exact contour,
medians over the 34 listeners' heads with each listener's sigma_mon (stages/stage3_summary.py).
Usage: python -m plots.fig_stage3
Output: figures/stage3_sphere.pdf
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter  # noqa: E402

from dirinfo import paths  # noqa: E402

INK, INK2 = "#1f1f1e", "#5e5d59"
plt.rcParams.update({"font.family": "serif", "font.serif": ["LM Roman 10"], "mathtext.fontset": "cm",
                     "font.size": 8, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK})


def main():
    z = np.load(paths.results("stage3_sh_maps.npz"))
    az, el = z["az"], z["el"]
    A, E = np.unique(az), np.unique(el)

    def grid(v):
        g = np.full((len(E), len(A)), np.nan)
        for x, a, e in zip(v, az, el):
            g[np.searchsorted(E, e), np.searchsorted(A, a)] = x
        return g

    fig, axs = plt.subplots(2, 2, figsize=(6.6, 3.9), sharex=True, sharey=True)
    panels = [(z["quad"][0], "(a) azimuth, Fisher matrix"), (z["quad"][1], "(b) elevation, Fisher matrix"),
              (z["exact"][0], "(c) azimuth, exact $d'=1$"), (z["exact"][1], "(d) elevation, exact $d'=1$")]
    for ax, (v, t) in zip(axs.flat, panels):
        m = ax.pcolormesh(A, E, grid(v), norm=LogNorm(1, 12), cmap="viridis", shading="nearest")
        ax.set_title(t, loc="left", fontsize=8.5, color=INK)
        ax.set_xticks(np.arange(-180, 181, 90))
        ax.set_yticks(np.arange(-30, 76, 30))
    for ax in axs[1]:
        ax.set_xlabel("azimuth (deg)")
    for ax in axs[:, 0]:
        ax.set_ylabel("elevation (deg)")
    cb = fig.colorbar(m, ax=axs, shrink=0.9, pad=0.02)
    cb.set_label("threshold at $d'=1$ (deg)")
    cb.ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    cb.ax.yaxis.set_major_formatter(ScalarFormatter())
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    fig.savefig(paths.figure("stage3_sphere.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
