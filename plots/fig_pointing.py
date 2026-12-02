"""Pointing responses against prediction. (a) At each target, the covariance of the local responses of all listeners
(Helmert contrasts pooled over listeners), against the same pooling of each listener's prediction at that model's
fitted scale: the observer's simulated MAP covariance plus motor scatter, and the bound J^-1 plus motor scatter.
(b, c) All listeners: Helmert contrasts in each target's predicted principal frame, whitened by the prediction at the
fitted scale; a correct predicted shape gives an isotropic cloud (unit circle).
Usage: python -m plots.fig_pointing
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from dirinfo import paths  # noqa: E402
from observer import pointing_summary as ps  # noqa: E402
from plots import sphere_draw as sd  # noqa: E402

OBS, BND = "#c4462a", "#3d5f94"
DEG2 = np.radians(1) ** 2
plt.rcParams.update({"font.family": "serif", "font.serif": ["LM Roman 10"], "mathtext.fontset": "cm",
                     "font.size": 8, "axes.edgecolor": sd.INK2})


def main():
    R = ps.load(paths.results("pointing.npy"))[0]
    fig = plt.figure(figsize=(6.6, 6.0))
    ax = fig.add_axes([0.08, 0.5, 0.9, 0.44])
    pool = ps.pooled(R)
    ns = [p["n"] for p in pool.values()]
    for (a0, el), p in pool.items():
        n = p["n"]
        for x0 in ((180.0, -180.0) if a0 == 180 else (a0,)):
            sd.glyph(ax, x0, el, DEG2 * p["cc"] / n, 1, sd.INK, alpha=0.3, lw=0.7)
            sd.glyph(ax, x0, el, DEG2 * p["observer"] / n, 1, OBS, fill=False, lw=1.0)
            sd.glyph(ax, x0, el, DEG2 * p["bound"] / n, 1, BND, fill=False, lw=0.9, ls=(0, (2, 1.5)))
    ax.set_xlim(200, -200), ax.set_ylim(-52, 78)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-180, 181, 45)), ax.set_yticks([-30, 0, 30, 60])
    ax.set_xticklabels([f"{a}°".replace("-", "\u2212") for a in range(-180, 181, 45)])
    ax.set_yticklabels(["\u221230°", "0°", "30°", "60°"])
    top = ax.secondary_xaxis("top")
    top.set_xticks([180, 90, 0, -90, -180], ["rear", "left", "front", "right", "rear"])
    top.tick_params(length=0, labelcolor=sd.INK2, labelsize=7)
    top.spines["top"].set_visible(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7, length=2, color=sd.INK2, labelcolor=sd.INK2)
    ax.set_xlabel("azimuth (as seen by the listener)"), ax.set_ylabel("elevation")
    ax.set_title(f"(a) local response covariance, {len(R)} listeners pooled per target ({min(ns)}–{max(ns)} "
                 "contrasts), 1 sd", loc="left", fontsize=8.5, pad=16)
    ax.legend([Patch(fc=sd.INK, alpha=0.3, ec=sd.INK), Line2D([], [], color=OBS, lw=1.0),
               Line2D([], [], color=BND, lw=0.9, ls=(0, (2, 1.5)))],
              ["measured", "observer + motor scatter", "bound + motor scatter"], loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=7.5)

    rng = np.random.default_rng(0)
    for k, (name, col, lab) in enumerate((("observer", OBS, "(b) observer"), ("bound", BND, "(c) bound"))):
        W = np.vstack([ps.per_listener(x, ps.models(x)[name])[1] for x in R])     # (minor, major), whitened
        st = ps.frame_stats(W)
        ax = fig.add_axes([0.1 + 0.45 * k, 0.06, 0.36, 0.3])
        sel = rng.permutation(len(W))
        ax.plot(W[sel, 1], W[sel, 0], ".", ms=1.6, color=col, alpha=0.25, mec="none")
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(t), np.sin(t), color=sd.INK, lw=0.9, label="predicted shape")
        Mx = W.T @ W / len(W)
        w, V = np.linalg.eigh(Mx[::-1, ::-1])
        e = V @ (np.sqrt(w)[:, None] * np.stack([np.cos(t), np.sin(t)]))
        ax.plot(e[0], e[1], color=col, lw=1.4, label="observed second moments")
        ax.set_aspect("equal"), ax.set_xlim(-4, 4), ax.set_ylim(-3, 3)
        ax.axhline(0, color=sd.GRID, lw=0.5, zorder=0), ax.axvline(0, color=sd.GRID, lw=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7, length=2, color=sd.INK2, labelcolor=sd.INK2)
        ax.set_xlabel("along predicted major axis (whitened)")
        if k == 0:
            ax.set_ylabel("along predicted minor axis")
        ax.set_title(f"{lab}: major/minor variance {st['major_over_minor']:.2f}, corr. {st['corr']:+.2f}",
                     loc="left", fontsize=8)
        ax.legend(loc="upper right", fontsize=6.5, frameon=False, handlelength=1.4)
    fig.text(0.02, 0.39, f"All {len(R)} listeners, {sum(len(x['contrasts']) for x in R)} contrasts", fontsize=8.5)
    fig.savefig(paths.figure("pointing.pdf"))
    fig.savefig(paths.figure("pointing.png"), dpi=220)


if __name__ == "__main__":
    main()
