"""Refine an embedding from plots/embedding.py on the 1-deg grid of the metric: first fundamental form matched cell by
cell, with a bending penalty, run to convergence. Reports how close the image of each d' = 1 ellipse is to a circle of
radius 1. The optimisation is long enough that floating-point differences between machines change the result slightly
(by under 1% of the size of the surface); results/embedding_*_fine.npz are the embeddings drawn in the paper.
Usage: python -m plots.embedding_refine [kind] [--bend B] [--iters N]
Output: results/embedding_<kind>_fine.npz
"""
import argparse
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from dirinfo import paths
from plots.embedding import fields, refine_metric


def ellipse_images(az, el, X, J, centres):
    """Distance from the image of the centre (min, max) and axis ratio of the image of each d' = 1 ellipse."""
    f = RegularGridInterpolator((np.r_[az, az[0] + 360], el), np.concatenate([X, X[:1]], 0))
    th = np.linspace(0, 2 * np.pi, 145)[:-1]
    out = []
    for a, e in centres:
        i, j = int(np.argmin(np.abs(az - a))), int(np.argmin(np.abs(el - e)))
        w, V = np.linalg.eigh(J[i, j])
        x = np.degrees(V @ (np.stack([np.cos(th), np.sin(th)]) / np.sqrt(w)[:, None]))
        p = np.c_[(az[i] + x[0] / np.cos(np.radians(el[j])) + 180) % 360 - 180, el[j] + x[1]]
        if p[:, 1].min() < el[0] or p[:, 1].max() > el[-1]:
            continue
        P = f(p)
        r = np.linalg.norm(P - f([[az[i], el[j]]])[0], axis=1)
        s = np.linalg.svd(P - P.mean(0), compute_uv=False)
        out.append((r.min(), r.max(), s[0] / s[1]))
    return np.array(out)


def report(name, az, el, X, J):
    drawn = [(a, e) for e in (-15, 15, 45) for a in range(-165, 180, 30)]
    grid = [(a, e) for e in range(-15, 61, 15) for a in range(-180, 180, 15)]
    for label, C in (("drawn", drawn), ("grid", grid)):
        q = ellipse_images(az, el, X, J, C)
        print(f"{name} {label:5s} n={len(q)} radius min/max: median {np.median(q[:, 0]):.2f}/{np.median(q[:, 1]):.2f},"
              f" extremes {q[:, 0].min():.2f}/{q[:, 1].max():.2f}; axis ratio median {np.median(q[:, 2]):.2f}, "
              f"95% {np.percentile(q[:, 2], 95):.2f}, max {q[:, 2].max():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", nargs="?", default="cues", choices=("cues", "cues125"))
    ap.add_argument("--bend", type=float, default=81.0)
    ap.add_argument("--iters", type=int, default=30000, help="L-BFGS iterations (converges before 30000)")
    a = ap.parse_args()
    z = np.load(paths.results(f"embedding_{a.kind}.npz"))
    az1, el1, J1 = fields(a.kind)
    f = RegularGridInterpolator((np.r_[z["az"], z["az"][0] + 360], z["el"]), np.concatenate([z["X"], z["X"][:1]], 0))
    A, E = np.meshgrid((az1 + 180) % 360 - 180, el1, indexing="ij")
    A = np.where(A < z["az"][0], A + 360, A)
    X = f(np.stack([A, E], -1))
    t0 = time.time()
    X = refine_metric(X, J1, az1, el1, float(np.diff(el1)[0]), a.bend, a.iters)
    print("%.0f s" % (time.time() - t0))
    report(f"{a.kind} fine bend={a.bend}", az1, el1, X, J1)
    np.savez(paths.results(f"embedding_{a.kind}_fine.npz"), az=az1, el=el1, X=X, J=J1, bend=a.bend, iters=a.iters)


if __name__ == "__main__":
    main()
