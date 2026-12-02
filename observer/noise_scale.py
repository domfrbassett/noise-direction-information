"""The observer at reduced noise (Table 5 of the paper) and without template patches: per results folder (one head),
the smaller eigenvalue of C relative to J_obs^-1, the variance ratios along the tangent axes, the diagonal of A from
the smallest offset, the comparison with A J_obs^-1 A^T, and the fraction of local responses; MAP and ML.
Usage: python -m observer.noise_scale FOLDER ...   (folders under results/, e.g. observer observer_noise0.5)
"""
import sys

import numpy as np

from dirinfo import paths

R2D = 180 / np.pi


def main(folders, sid=1):
    for name in folders:
        d = np.load(paths.results(name, f"P{sid:04d}.npz"))
        G = d["g"] / R2D ** 2
        print(name, "patch templates median", int(np.median(d["patch_n"])), "max", d["patch_n"].max())
        for est in ("ml", "map"):
            C, A = d[f"C_{est}"], d[f"A_{est}"]
            e, vaz, vel, eb, a11, a22 = [], [], [], [], [], []
            for i in range(len(G)):
                if not np.all(np.isfinite(C[i])):
                    continue
                w, V = np.linalg.eigh(G[i])
                Gh = V @ np.diag(np.sqrt(w)) @ V.T
                e.append(np.linalg.eigvalsh(Gh @ C[i] @ Gh)[0])
                gi = np.linalg.inv(G[i])
                vaz.append(C[i][0, 0] / gi[0, 0])
                vel.append(C[i][1, 1] / gi[1, 1])
                Ai = A[0, i]
                if np.all(np.isfinite(Ai)):
                    eb.append(np.min(np.linalg.eigvals(np.linalg.solve(Ai @ gi @ Ai.T, C[i])).real))
                    a11.append(Ai[0, 0])
                    a22.append(Ai[1, 1])
            e, eb = np.array(e), np.array(eb)
            print(f"  {est}: C/J^-1 min eig median {np.median(e):.2f} below 1 {np.mean(e < 1):.2f} | "
                  f"var ratio az {np.median(vaz):.2f} el {np.median(vel):.2f} | "
                  f"A az {np.median(a11):.2f} el {np.median(a22):.2f} | "
                  f"C/AJA min eig {np.median(eb):.2f} below 1 {np.mean(eb < 1):.2f} | "
                  f"local {np.median(d[f'local_{est}'][:, 0]):.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
