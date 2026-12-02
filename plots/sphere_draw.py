"""Ellipse drawing on azimuth-elevation grids and the log-Euclidean mean of SPD matrices."""
import numpy as np
from matplotlib.patches import Ellipse

INK, INK2, GRID = "#1f1f1e", "#5e5d59", "#d9d7d2"


def logmean(S):
    """Log-Euclidean mean over axis 0 of SPD matrices (..., 2, 2)."""
    w, V = np.linalg.eigh(S)
    L = np.einsum("...ij,...j,...kj->...ik", V, np.log(w), V).mean(0)
    w, V = np.linalg.eigh(L)
    return np.einsum("...ij,...j,...kj->...ik", V, np.exp(w), V)


def glyph(ax, x0, y0, S, scale, color, fill=True, lw=0.6, alpha=0.4, ls="-", zorder=3):
    """True-shape ellipse {x: x^T S^-1 x = scale^2} (S in rad^2, tangent basis) at (x0, y0) in a plot whose x data is
    azimuth (the axis may be inverted for display): the tangent direction of increasing azimuth maps to +x data."""
    w, V = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    sd = np.degrees(np.sqrt(w)) * scale
    ax.add_patch(Ellipse((x0, y0), 2 * sd[1], 2 * sd[0], angle=ang, fc=color if fill else "none",
                         ec=color, lw=lw, alpha=alpha if fill else 1, ls=ls, zorder=zorder))
