"""Variance of the observer's local MAP responses and the Hammersley-Chapman-Robbins bound, each relative to J_obs^-1
along its short and long axes, median over the 34 listeners' heads (observer/simulate.py, observer/hcr.py).
Usage: python -m plots.fig_bounds
"""
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from dirinfo import paths
from plots import style
from plots.style import INK, plt

style.use()
R2D = 180 / np.pi


def main():
    files = sorted(paths.results("observer").glob("P*.npz"))
    resp, hcr = [], []
    for f in files:
        d = np.load(f)
        h = np.load(paths.results("hcr", f.name))
        rr = np.full((len(d["azel"]), 2), np.nan)
        for i in range(len(rr)):
            lam, V = np.linalg.eigh(np.linalg.inv(d["g"][i]) * R2D ** 2)
            C = d["C_map"][i]
            if np.all(np.isfinite(C)):
                rr[i] = [V[:, k] @ C @ V[:, k] / lam[k] for k in range(2)]
        resp.append(rr)
        hcr.append(h["hcr"] / h["crb"])
    resp, hcr = np.nanmedian(resp, 0), np.median(hcr, 0)
    azel = d["azel"]
    cmap = LinearSegmentedColormap.from_list("div", style.DIVERGING)
    fig, axs = plt.subplots(2, 2, figsize=(11, 4.4), constrained_layout=True, sharex=True, sharey=True)
    panels = ((resp[:, 0], r"response variance / $J_{\mathrm{obs}}^{-1}$, short axis of $J_{\mathrm{obs}}^{-1}$"),
              (resp[:, 1], r"response variance / $J_{\mathrm{obs}}^{-1}$, long axis"),
              (hcr[:, 0], r"HCR bound / $J_{\mathrm{obs}}^{-1}$, short axis"),
              (hcr[:, 1], r"HCR bound / $J_{\mathrm{obs}}^{-1}$, long axis"))
    for ax, (v, title) in zip(axs.ravel(), panels):
        im = style.heat_map(ax, style.direction_grid(azel, v), LogNorm(0.25, 4), cmap, ".1f", (0.45, 2.2))
        ax.set_title(title, loc="left")
    for ax in axs[1]:
        ax.set_xlabel("azimuth (0° front, 90° left)")
    for ax in axs[:, 0]:
        ax.set_ylabel("elevation")
    cb = fig.colorbar(im, ax=axs, shrink=0.8, ticks=[0.25, 0.5, 1, 2, 4])
    cb.ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which="minor", length=0)
    fig.suptitle(f"Median over {len(files)} listeners (localisation observer, fitted noise, MAP, no motor scatter)",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.savefig(paths.figure("bound_maps.png"), dpi=200)
    print("short/long response ratio median", np.nanmedian(resp, 0), " HCR/CRB median", np.median(hcr, 0),
          " HCR/CRB max", hcr.max(0))


if __name__ == "__main__":
    main()
