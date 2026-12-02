"""Observer response covariance against the bound J_obs^-1 with motor scatter: von Mises-Fisher scatter of each
listener's sigma_motor applied to the simulated MAP responses and to Gaussian samples of J_obs^-1 in the tangent plane,
local responses selected after it; medians of the extreme generalised eigenvalues per region.
Usage: python -m observer.motor_scatter [results folder, default observer]
"""
import json
import sys

import numpy as np

from dirinfo import observer as s
from dirinfo import paths
from dirinfo.pge import sigma_to_kappa

NB = 20000


def main(folder):
    rows = []
    for f in sorted(folder.glob("P*.npz")):
        d = np.load(f)
        kappa = sigma_to_kappa(json.loads(str(d["params"]))["sigma_motor"])
        rng = np.random.default_rng(int(d["subject"]))
        for i in range(len(d["azel"])):
            r = d["targets"][i, 0]
            u1, u2 = s.basis(r)
            rm = s.vmf_perturb(d["resp_map"][i].astype(float), kappa, rng)
            rm /= np.linalg.norm(rm, axis=1, keepdims=True)
            Co = np.cov(s.log_map(r, u1, u2, rm[s.local_mask(rm, r)]).T)
            g = rng.multivariate_normal(np.zeros(2), np.linalg.inv(d["g"][i]), NB)
            pb = s.vmf_perturb(s.exp_map(r, g[:, :1] * u1 + g[:, 1:] * u2), kappa, rng)
            Cb = np.cov(s.log_map(r, u1, u2, pb[s.local_mask(pb, r)]).T)
            e = np.sort(np.linalg.eigvals(np.linalg.solve(Cb, Co)).real)
            rows.append((*d["azel"][i], *e))
    T = np.array(rows)
    lat = np.abs(((T[:, 0] + 180) % 360) - 180)
    for name, m in [("all", np.ones(len(T), bool)), ("front", (lat <= 30) & (T[:, 1] == 0)),
                    ("side", (lat >= 60) & (lat <= 120) & (T[:, 1] == 0)), ("rear", (lat >= 150) & (T[:, 1] == 0)),
                    ("el -20", T[:, 1] == -20), ("el 20", T[:, 1] == 20), ("el 45", T[:, 1] == 45)]:
        print(f"{name:7s} n {m.sum():4d}  with motor min/max {np.median(T[m, 2]):.2f} / {np.median(T[m, 3]):.2f}")


if __name__ == "__main__":
    main(paths.results(sys.argv[1] if len(sys.argv) > 1 else "observer"))
