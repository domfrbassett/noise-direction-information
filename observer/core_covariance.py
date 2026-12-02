"""Covariance of the central part of the observer's local responses (minimum covariance determinant, 75% support)
against the full covariance, along the axes of J_obs^-1, relative to J_obs^-1; MAP responses.
Usage: python -m observer.core_covariance [results folder, default observer]
"""
import sys

import numpy as np
from sklearn.covariance import MinCovDet

from dirinfo import observer as ob
from dirinfo import paths

R2D = 180 / np.pi


def main(folder):
    out = []
    for f in sorted(folder.glob("P*.npz")):
        d = np.load(f)
        for i in range(len(d["azel"])):
            r = d["targets"][i, 0]
            u1, u2 = ob.basis(r)
            p = d["resp_map"][i].astype(float)
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            loc = ob.local_mask(p, r)
            if loc.sum() < 50:
                continue
            x = ob.log_map(r, u1, u2, p[loc])
            lam, V = np.linalg.eigh(np.linalg.inv(d["g"][i]) * R2D ** 2)          # narrow, wide
            Cr = MinCovDet(support_fraction=0.75, random_state=0).fit(x).covariance_
            Cc = np.cov(x.T)
            lat = abs(((d["azel"][i, 0] + 180) % 360) - 180)
            out.append([lat, d["azel"][i, 1]] + [V[:, k] @ Cc @ V[:, k] / lam[k] for k in range(2)]
                       + [V[:, k] @ Cr @ V[:, k] / lam[k] for k in range(2)])
    o = np.array(out)
    print("directions", len(o))
    print("median ratio to J^-1 along its axes: full covariance narrow %.2f wide %.2f | "
          "core (MCD, 75%%) narrow %.2f wide %.2f" % tuple(np.median(o[:, 2:], 0)))
    print("fraction below 1: full narrow %.2f wide %.2f | core narrow %.2f wide %.2f" % tuple(np.mean(o[:, 2:] < 1, 0)))
    lat, el = o[:, 0], o[:, 1]
    for name, m in (("front", (lat <= 30) & (el == 0)), ("side", (lat >= 60) & (lat <= 120) & (el == 0)),
                    ("rear", (lat >= 150) & (el == 0)), ("el 45", el == 45)):
        print(f"{name:6s} full {np.median(o[m, 2]):.2f} / {np.median(o[m, 3]):.2f}  "
              f"core {np.median(o[m, 4]):.2f} / {np.median(o[m, 5]):.2f}")


if __name__ == "__main__":
    main(paths.results(sys.argv[1] if len(sys.argv) > 1 else "observer"))
