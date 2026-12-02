"""Colours and matplotlib settings shared by the figures."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def use(size=9):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["LM Roman 10"], "mathtext.fontset": "cm",
                         "font.size": size, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlesize": size + 0.5, "axes.titlecolor": INK})


def despine(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

DIVERGING = ["#104281", "#3987e5", "#f0efec", "#e05a4f", "#8f1f1f"]
ELEVATIONS = [-20, 0, 20, 45]


def direction_grid(azel, values):
    """Values at the 96 grid directions as a (4 elevations, 24 azimuths) array."""
    G = np.full((4, 24), np.nan)
    for (a, e), x in zip(azel, values):
        G[ELEVATIONS.index(int(e)), int(a) // 15] = x
    return G


def heat_map(ax, G, norm, cmap, fmt, light):
    """Annotated map of a direction grid; light = (lo, hi) range of values drawn with dark text."""
    im = ax.pcolormesh(np.arange(0, 375, 15) - 7.5, np.arange(5) - 0.5, G, cmap=cmap, norm=norm, edgecolors="#fcfcfb",
                       linewidth=1.5)
    for (j, k), x in np.ndenumerate(G):
        ax.text(k * 15, j, format(x, fmt), ha="center", va="center", fontsize=6.3 if fmt == ".1f" else 6,
                color=INK if light[0] < x < light[1] else "#fcfcfb")
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"{e}°" for e in ELEVATIONS])
    ax.set_xticks(range(0, 360, 45))
    ax.set_xticklabels([f"{a}°" for a in range(0, 360, 45)])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    return im
