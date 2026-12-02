"""Hammersley-Chapman-Robbins bound against J_obs^-1 along the axes of J_obs^-1, from the observer's cue field, at the
96 grid directions; displacements from 0.05 to 40 deg in all directions.
Usage: python -m observer.hcr [--subjects ID ...] [--jobs N]
Output: results/hcr/P####.npz
"""
import argparse
from multiprocessing import Pool

import numpy as np

from dirinfo import hrtf, paths
from dirinfo import observer as ob

OUT = paths.results("hcr")
RADII = np.geomspace(0.05, 40.0, 70)                    # deg
ANG = np.radians(np.arange(0, 180, 2.5))
ANG = np.concatenate([ANG, ANG + np.pi])


def run(sid):
    out = OUT / f"P{sid:04d}.npz"
    if out.exists():
        return sid
    bl = ob.make_listener(sid, *ob.listener_params(sid))
    F = ob.CueField(bl.target)
    w = 1 / np.sqrt(np.diag(bl.target.sigma_matrix(bl.parameters)))
    r0, azel = ob.grid_directions()
    res = dict(crb=[], hcr=[], arg=[], axes=[], g=[])
    rr, aa = np.meshgrid(RADII, ANG, indexing="ij")
    dl = np.stack([rr.ravel() * np.cos(aa.ravel()), rr.ravel() * np.sin(aa.ravel())], 1)     # deg, (u1, u2)
    for r in r0:
        g, u1, u2 = ob.fisher(F, r, w)
        lam, V = np.linalg.eigh(np.linalg.inv(g) * (180 / np.pi) ** 2)                          # narrow, wide
        f0 = F(r[None])[0] * w
        p = ob.exp_map(r, np.radians(dl[:, :1]) * u1 + np.radians(dl[:, 1:]) * u2)
        chi2 = np.expm1(np.minimum(np.sum((F(p) * w - f0) ** 2, 1), 700))
        hc, ag = [], []
        for k in range(2):
            q = (dl @ V[:, k]) ** 2 / chi2
            j = np.argmax(q)
            hc.append(q[j])
            ag.append(dl[j])
        res["crb"].append(lam)
        res["hcr"].append(hc)
        res["arg"].append(ag)
        res["axes"].append(V)
        res["g"].append(g)
    np.savez(out, **{k: np.array(v) for k, v in res.items()}, azel=azel)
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
