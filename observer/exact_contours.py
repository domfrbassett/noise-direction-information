"""Exact d' = 1 contours of the observer's cue field against the ellipse of J_obs, at the 96 grid directions: radius
at which the whitened cue distance reaches 1 along 72 directions in the tangent plane.
Usage: python -m observer.exact_contours [--subjects ID ...] [--jobs N]
Output: results/exact_contours/P####.npz
"""
import argparse
from multiprocessing import Pool

import numpy as np

from dirinfo import hrtf, paths
from dirinfo import observer as ob

OUT = paths.results("exact_contours")
RADII = np.geomspace(0.05, 45.0, 220)
ANG = np.radians(np.arange(0, 360, 5.0))


def crossing(dp, radii):
    """Smallest radius at which d' reaches 1, linear between samples; NaN if it is not reached."""
    j = np.argmax(dp >= 1.0)
    if dp[j] < 1.0:
        return np.nan
    return radii[j] if j == 0 else np.interp(1.0, dp[j - 1:j + 1], radii[j - 1:j + 1])


def run(sid):
    out = OUT / f"P{sid:04d}.npz"
    if out.exists():
        return sid
    bl = ob.make_listener(sid, *ob.listener_params(sid))
    F = ob.CueField(bl.target)
    w = 1 / np.sqrt(np.diag(bl.target.sigma_matrix(bl.parameters)))
    r0, azel = ob.grid_directions()
    dirs = np.stack([np.cos(ANG), np.sin(ANG)], 1)
    exact, quad, gs = [], [], []
    for r in r0:
        g, u1, u2 = ob.fisher(F, r, w)
        g = g / (180 / np.pi) ** 2                                          # deg^-2
        f0 = F(r[None])[0] * w
        tv = dirs[:, :1] * u1 + dirs[:, 1:] * u2
        p = ob.exp_map(r, (np.radians(RADII)[None, :, None] * tv[:, None, :]).reshape(-1, 3))
        DP = np.sqrt(np.sum((F(p) * w - f0) ** 2, 1)).reshape(len(ANG), len(RADII))
        exact.append([crossing(dp, RADII) for dp in DP])
        quad.append(np.einsum("ki,ij,kj->k", dirs, g, dirs) ** -0.5)
        gs.append(g)
    np.savez(out, exact=np.array(exact), quad=np.array(quad), g=np.array(gs), ang=ANG, azel=azel)
    return sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=list(hrtf.LISTENERS_34))
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.jobs) as p:
        for sid in p.imap_unordered(run, a.subjects):
            print(sid, flush=True)


if __name__ == "__main__":
    main()
