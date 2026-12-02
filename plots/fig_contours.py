"""Exact d' = 1 contours of the observer's cue field and the ellipse of J_obs: one head at four directions, and the
ratio of exact to quadratic thresholds for azimuthal and elevation moves, median over the 34 listeners' heads
(observer/exact_contours.py).
Usage: python -m plots.fig_contours [head, default 1]
"""
import sys

import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from dirinfo import paths
from plots import style
from plots.style import GRID, INK, plt

style.use()
DIRECTIONS = [((0, 0), "front"), ((60, 0), "side, 60° azimuth"), ((180, 0), "rear"),
              ((0, 45), "front, 45° elevation")]


def main(sid):
    files = sorted(paths.results("exact_contours").glob("P*.npz"))
    E = np.array([np.load(f)["exact"] for f in files])
    Q = np.array([np.load(f)["quad"] for f in files])
    d = np.load(files[0])
    ang, azel = d["ang"], d["azel"]
    s = [f.stem for f in files].index(f"P{sid:04d}")
    fig = plt.figure(figsize=(11, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9])
    for c, ((a, e), name) in enumerate(DIRECTIONS):
        ax = fig.add_subplot(gs[0, c])
        i = int(np.where((azel[:, 0] == a) & (azel[:, 1] == e))[0][0])
        for rad, col, ls, lab in ((Q[s, i], style.BLUE, "--", "quadratic ($J_{\\mathrm{obs}}$ ellipse)"),
                                  (E[s, i], style.ORANGE, "-", "exact $d'=1$ contour")):
            x, y = rad * np.cos(ang), rad * np.sin(ang)
            ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], color=col, ls=ls, lw=2, label=lab)
        lim = 1.15 * np.nanmax([Q[s, i].max(), E[s, i].max()])
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        style.despine(ax)
        ax.set_title(name, loc="left")
        ax.set_xlabel("azimuthal offset (°)")
        if c == 0:
            ax.set_ylabel("elevation offset (°)")
            handles, labels = ax.get_legend_handles_labels()
    cmap = LinearSegmentedColormap.from_list("div", style.DIVERGING)
    deg = np.degrees(ang)
    ratio = E / Q
    el_moves = np.nanmedian(ratio[:, :, np.isin(deg, [90, 270])], (0, 2))
    az_moves = np.nanmedian(ratio[:, :, np.isin(deg, [0, 180])], (0, 2))
    for c, (v, title) in enumerate(((az_moves, "exact / quadratic threshold, azimuthal moves"),
                                    (el_moves, "exact / quadratic threshold, elevation moves"))):
        ax = fig.add_subplot(gs[1, 2 * c:2 * c + 2])
        im = style.heat_map(ax, style.direction_grid(azel, v), LogNorm(0.5, 2), cmap, ".2f", (0.62, 1.6))
        ax.set_title(title, loc="left")
        ax.set_xlabel("azimuth (0° front, 90° left)")
    cb = fig.colorbar(im, ax=fig.axes[-2:], shrink=0.9, ticks=[0.5, 0.71, 1, 1.41, 2])
    cb.ax.set_yticklabels(["0.5", "0.71", "1", "1.41", "2"])
    cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which="minor", length=0)
    cb.outline.set_visible(False)
    fig.suptitle(f"Exact $d'=1$ contours and the ellipse of $J_{{\\mathrm{{obs}}}}$. Top: P{sid:04d}. "
                 f"Bottom: median over {len(files)} listeners", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=8.5, frameon=False)
    fig.savefig(paths.figure("dprime_contours.png"), dpi=200)
    print("azimuthal moves median", np.nanmedian(az_moves), "elevation moves median", np.nanmedian(el_moves))
    m = (azel[:, 1] == 0) & ((azel[:, 0] <= 30) | (azel[:, 0] >= 330))
    k90, k0 = np.isin(deg, [90, 270]), np.isin(deg, [0, 180])
    print("front, el 0: exact el %.2f quad el %.2f | exact az %.2f quad az %.2f"
          % (np.nanmedian(E[:, m][:, :, k90]), np.nanmedian(Q[:, m][:, :, k90]),
             np.nanmedian(E[:, m][:, :, k0]), np.nanmedian(Q[:, m][:, :, k0])))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
