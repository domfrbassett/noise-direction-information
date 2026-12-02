"""How the cues combine: at six directions, the d'=1 regions of the ITD and the ILD alone (bands: one cue constrains
one direction), of the spectral cues alone (ellipse) and of all cues (filled), for one head. Axes: tangent offsets,
azimuth increasing to the left (as seen by the listener).
Usage: python -m plots.fig_cues
Output: figures/cue_combination.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402

from dirinfo import matrices, paths  # noqa: E402
from plots import sphere_draw as sd  # noqa: E402

HEAD = 1
DIRS = [(0, 0, "front"), (45, 0, "45° left"), (90, 0, "left, 90°"), (-180, 0, "rear"), (45, 30, "45° left, 30° up"),
        (0, 60, "front, 60° up")]
COL = {"itd": "#2a78d6", "ild": "#1baf7a", "spectral": "#d9822b", "all": "#8a5cc2"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["LM Roman 10"], "mathtext.fontset": "cm",
                     "font.size": 8, "axes.edgecolor": sd.INK2})


def region(G, n=200):
    """Boundary of {x: x^T G x = 1} in degrees, data coordinates (e1, e2); the x axis is inverted for display."""
    w, V = np.linalg.eigh(G)
    t = np.linspace(0, 2 * np.pi, n)
    x = V @ (np.stack([np.cos(t), np.sin(t)]) / np.sqrt(w)[:, None])
    return np.degrees(np.c_[x[0], x[1]])


def band(ax, G, L, color, ls):
    w, V = np.linalg.eigh(G)
    g = V[:, 1]
    h = np.degrees(1 / np.sqrt(w[1]))
    p = np.array([-g[1], g[0]])
    t = np.array([-3 * L, 3 * L])
    for s in (1, -1):
        ax.plot(s * h * g[0] + t * p[0], s * h * g[1] + t * p[1], color=color, lw=1.3, ls=ls)
    q = np.array([[h, 3 * L], [h, -3 * L], [-h, -3 * L], [-h, 3 * L]])
    if h < L:
        ax.add_patch(Polygon(q[:, :1] * g + q[:, 1:] * p, closed=True, fc=color, ec="none", alpha=0.07))
    return h


def main():
    d = matrices.load()
    hi = list(d["heads"]).index(HEAD)
    G = d["G"][hi]
    az, el = d["az"], d["el"]
    fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.9))
    for ax, (a, e, name) in zip(axs.ravel(), DIRS):
        i = int(np.where((az == a) & (el == e))[0][0])
        Gs, Gl, Gt = G[i]
        B = region(Gs + Gl + Gt)
        L = 1.9 * np.abs(B).max()
        hs = {}
        for k, Gk, ls in (("itd", Gt, "-"), ("ild", Gl, (0, (4, 2)))):
            hs[k] = band(ax, Gk, L, COL[k], ls)
        S = region(Gs)
        ax.plot(S[:, 0], S[:, 1], color=COL["spectral"], lw=1.3)
        ax.add_patch(Polygon(B, closed=True, fc=COL["all"], ec=COL["all"], alpha=0.55, lw=1))
        ax.set_xlim(L, -L), ax.set_ylim(-L, L)
        ax.set_aspect("equal")
        ax.axhline(0, color=sd.GRID, lw=0.5, zorder=0), ax.axvline(0, color=sd.GRID, lw=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7, length=2, color=sd.INK2, labelcolor=sd.INK2)
        ax.set_title(name, loc="left", fontsize=8)
        off = [f"{k.upper()} ±{h:.0f}°" for k, h in hs.items() if h > L]
        if off:
            ax.text(0.97, 0.03, ", ".join(off) + " (outside)", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6.5, color=sd.INK2)
    for ax in axs[1]:
        ax.set_xlabel("azimuthal offset (°)")
    for ax in axs[:, 0]:
        ax.set_ylabel("elevation offset (°)")
    fig.legend([Line2D([], [], color=COL["itd"], lw=1.3), Line2D([], [], color=COL["ild"], lw=1.3, ls=(0, (4, 2))),
                Line2D([], [], color=COL["spectral"], lw=1.3), Patch(fc=COL["all"], alpha=0.55, ec=COL["all"])],
               ["ITD alone", "ILD alone", "spectral cues alone", "all cues"], loc="upper center", ncol=4,
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(paths.figure("cue_combination.pdf"))
    fig.savefig(paths.figure("cue_combination.png"), dpi=220)


if __name__ == "__main__":
    main()
