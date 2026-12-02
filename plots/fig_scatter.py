"""Local MAP responses of the observer for one head at four directions, with two-standard-deviation ellipses of
J_obs^-1, of the biased bound A J_obs^-1 A^T and of the response covariance (observer/simulate.py).
Usage: python -m plots.fig_scatter [head, default 1]
"""
import sys

import numpy as np

from dirinfo import observer as ob
from dirinfo import paths
from plots import style
from plots.style import GRID, INK, MUTED, plt

style.use()
R2D = 180 / np.pi
DIRECTIONS = [((0, 0), "front"), ((60, 0), "side, 60° azimuth"), ((180, 0), "rear"),
              ((0, 45), "front, 45° elevation")]
T = np.linspace(0, 2 * np.pi, 300)


def ellipse(M, k=2.0):
    w, V = np.linalg.eigh(M)
    return (V @ (np.sqrt(w)[:, None] * np.stack([np.cos(T), np.sin(T)]))).T * k


def main(sid):
    d = np.load(paths.results("observer", f"P{sid:04d}.npz"))
    azel = d["azel"]
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.3), constrained_layout=True)
    for ax, ((a, e), name) in zip(axs, DIRECTIONS):
        i = int(np.where((azel[:, 0] == a) & (azel[:, 1] == e))[0][0])
        r = d["targets"][i, 0]
        u1, u2 = ob.basis(r)
        p = d["resp_map"][i].astype(float)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        loc = ob.local_mask(p, r)
        x = ob.log_map(r, u1, u2, p[loc])
        gi = np.linalg.inv(d["g"][i]) * R2D ** 2
        A = d["A_map"][1, i]
        C = d["C_map"][i]
        ax.scatter(x[:, 0], x[:, 1], s=2, color=MUTED, alpha=0.25, lw=0, rasterized=True)
        for M, c, ls, lab in ((gi, style.BLUE, "--", r"$J_{\mathrm{obs}}^{-1}$"),
                              (A @ gi @ A.T, style.ORANGE, ":", r"$AJ_{\mathrm{obs}}^{-1}A^{\mathsf{T}}$"),
                              (C, style.GREEN, "-", "response covariance")):
            z = ellipse(M)
            ax.plot(z[:, 0], z[:, 1], color=c, ls=ls, lw=2, label=lab)
        lim = 2.6 * np.sqrt(max(np.linalg.eigvalsh(C).max(), np.linalg.eigvalsh(gi).max()))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        style.despine(ax)
        ax.set_title(f"{name}\n{loc.mean() * 100:.0f}% of responses local", loc="left")
        ax.set_xlabel("azimuthal offset (°)")
    axs[0].set_ylabel("elevation offset (°)")
    axs[0].legend(loc="lower left", fontsize=8, frameon=False, handlelength=2.6)
    fig.suptitle(f"Model MAP responses (P{sid:04d}, no motor scatter) with 2-sd ellipses", x=0.01, ha="left",
                 color=INK, fontsize=10.5)
    fig.savefig(paths.figure(f"response_scatter_P{sid:04d}.png"), dpi=200)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
