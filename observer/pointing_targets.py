"""Per-target comparison of the pooled local pointing scatter with the pooled predictions (as in the pointing
figure, panel a): angle between the major axes, and the ratio of the measured variances along the predicted major and
minor axes, each relative to the prediction. Targets at the pole are left out (no common tangent frame).
Usage: python -m observer.pointing_targets [results file, default pointing.npy]
"""
import sys

import numpy as np

from dirinfo import paths
from observer.pointing_summary import load, pooled


def main(path):
    pool = pooled(load(path)[0])
    ns = [p["n"] for p in pool.values()]
    print(f"targets {len(pool)}, contrasts per target {min(ns)}-{max(ns)}")
    for k in ("observer", "bound"):
        ang, ratio, keys = [], [], []
        for key, p in pool.items():
            M, P = p["cc"] / p["n"], p[k] / p["n"]
            w, V = np.linalg.eigh(P)
            _, Vm = np.linalg.eigh(M)
            ang.append(np.degrees(np.arccos(min(1.0, abs(V[:, 1] @ Vm[:, 1])))))
            ratio.append((V[:, 1] @ M @ V[:, 1] / w[1]) / (V[:, 0] @ M @ V[:, 0] / w[0]))
            keys.append(key)
        ang, ratio = np.array(ang), np.array(ratio)
        median_plane = np.array([abs(a) in (0, 180) for a, _ in keys])
        big = sorted(keys[i] for i in np.where(ang > 45)[0])
        print(f"{k}: median angle {np.median(ang):.1f}, median plane max {ang[median_plane].max():.1f}, "
              f">45 at {len(big)} {big} | ratio < 1 at {(ratio < 1).sum()} of {len(ratio)}, "
              f"median {np.median(ratio):.2f}")


if __name__ == "__main__":
    main(paths.results(sys.argv[1] if len(sys.argv) > 1 else "pointing.npy"))
