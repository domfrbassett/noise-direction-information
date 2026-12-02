"""Bootstrap intervals for the smaller eigenvalue of the observer's response covariance relative to J_obs^-1:
fraction of directions whose 95% interval lies entirely below 1, overall and by region (500 resamples of the trials
at each direction, MAP responses).
Usage: python -m observer.bootstrap [results folder, default observer]
"""
import sys

import numpy as np

from dirinfo import observer as ob
from dirinfo import paths

R2D = 180 / np.pi
NB = 500


def main(folder):
    rng = np.random.default_rng(0)
    out = []
    files = sorted(folder.glob("P*.npz"))
    for f in files:
        d = np.load(f)
        resp = d["resp_map"]
        for i in range(len(d["azel"])):
            r = d["targets"][i, 0]
            u1, u2 = ob.basis(r)
            p = resp[i].astype(float)
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            loc = ob.local_mask(p, r)
            if loc.sum() < 20:
                continue
            x = ob.log_map(r, u1, u2, p[loc])
            w, V = np.linalg.eigh(d["g"][i] / R2D ** 2)
            y = x @ (V @ np.diag(np.sqrt(w)) @ V.T)                 # whitened by J: the bound is I
            idx = rng.integers(0, len(y), (NB, len(y)))
            yb = y[idx]
            yb = yb - yb.mean(1, keepdims=True)
            eb = np.linalg.eigvalsh(np.einsum("bni,bnj->bij", yb, yb) / (len(y) - 1))[:, 0]
            e0 = np.linalg.eigvalsh(np.cov(y.T))[0]
            out.append((e0, *np.quantile(eb, [0.025, 0.975]), *d["azel"][i], loc.mean()))
    o = np.array(out)
    print(f"{len(files)} heads, {len(o)} directions")
    print(f"smaller eigenvalue of C relative to J^-1: median {np.median(o[:, 0]):.2f}")
    print(f"point estimate below 1: {np.mean(o[:, 0] < 1):.2f}; "
          f"95% interval entirely below 1: {np.mean(o[:, 2] < 1):.2f}; entirely above 1: {np.mean(o[:, 1] > 1):.2f}")
    print(f"median interval width: {np.median(o[:, 2] - o[:, 1]):.2f}")
    lat, el = np.abs(((o[:, 3] + 180) % 360) - 180), o[:, 4]
    below = o[:, 2] < 1
    for name, m in (("front", (lat <= 30) & (el == 0)), ("side", (lat >= 60) & (lat <= 120) & (el == 0)),
                    ("rear", (lat >= 150) & (el == 0)), ("el -20", el == -20), ("el 0", el == 0),
                    ("el 20", el == 20), ("el 45", el == 45)):
        print(f"{name:7s} interval below 1: {np.mean(below[m]):.2f}  "
              f"share of all such: {below[m].sum() / below.sum():.2f}")


if __name__ == "__main__":
    main(paths.results(sys.argv[1] if len(sys.argv) > 1 else "observer"))
