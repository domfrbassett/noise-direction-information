"""Spherical-harmonic order of the observer's cue field: Fisher thresholds, exact d' = 1 thresholds along azimuth and
elevation, and the 10-fold cross-validated error of predicting the cues at held-out measured directions (rms d'), per
order, at the 96 grid directions.
Usage: python -m observer.order_sweep [--subjects ID ...] [--jobs N]
Output: results/order_sweep/P####.npz
"""
import argparse
from multiprocessing import Pool

import numpy as np

from dirinfo import hrtf, paths
from dirinfo import observer as ob
from observer.exact_contours import crossing

OUT = paths.results("order_sweep")
ORDERS = [4, 6, 8, 10, 12, 15, 20, 25, 30, 35, 44]
RADII = np.geomspace(0.05, 45.0, 220)


def run(sid):
    out = OUT / f"P{sid:04d}.npz"
    if out.exists():
        return sid
    bl = ob.make_listener(sid, *ob.listener_params(sid))
    ar = bl.target
    w = 1 / np.sqrt(np.diag(ar.sigma_matrix(bl.parameters)))
    meas = ar.coords.cartesian / np.linalg.norm(ar.coords.cartesian, axis=1, keepdims=True)
    feats = ar.features
    cues = ob.cue_list(ar)
    r0, azel = ob.grid_directions()
    fold = np.random.default_rng(sid).permutation(len(meas)) % 10
    G, EX, CV, CVF = [], [], [], []
    for N in ORDERS:
        F = ob.CueField(ar, N)
        gN, exN = [], []
        for r in r0:
            g, u1, u2 = ob.fisher(F, r, w)
            gN.append(g / (180 / np.pi) ** 2)                                # deg^-2
            f0 = F(r[None])[0] * w
            rays = np.array([u1, -u1, u2, -u2])
            p = ob.exp_map(r, (np.radians(RADII)[None, :, None] * rays[:, None, :]).reshape(-1, 3))
            dp = np.sqrt(np.sum((F(p) * w - f0) ** 2, 1)).reshape(4, -1)
            exN.append([crossing(dp[k], RADII) for k in range(4)])
        err = np.zeros(len(meas))
        for k in range(10):
            tr = fold != k
            Fk = ob.CueField(ar, N, coef=ob.fit_cues(ar.coords[tr], [c[tr] for c in cues], N))
            err[~tr] = np.sum(((Fk(meas[~tr]) - feats[~tr]) * w) ** 2, 1)
        G.append(gN)
        EX.append(exN)
        CV.append(np.sqrt(np.mean(err)))
        CVF.append(err)
    np.savez(out, orders=ORDERS, g=np.array(G), exact=np.array(EX), cv_rms=np.array(CV), cv_err=np.array(CVF),
             azel=azel, meas_azel=np.stack([ar.coords.azimuth, ar.coords.elevation], 1))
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
