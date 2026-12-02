"""Summary of stage 1: thresholds at d' = 1 (deg) and ratios of Table 2, medians over heads.

Usage: python -m stages.stage1_summary
Output: results/stage1_sh_summary.json (results/stage1_summary.json with DTF_FIELD=bary)
"""
from __future__ import annotations

import json

import numpy as np

from dirinfo import field, hrtf, paths

RES = paths.RESULTS
STAGE = field.results_dir("stage1")


def threshold(J, u):
    return np.degrees((np.einsum("i,...ij,j->...", u, J, u)) ** -0.5)


def main():
    files = [STAGE / f"{s:04d}.npz" for s in hrtf.LISTENERS_34]
    assert not any(f.stem == "0203" for f in files)
    z0 = np.load(files[0])
    az, el = z0["az"], z0["el"]
    deltas, noise, versions = list(z0["deltas"]), list(z0["noise_db"]), list(z0["versions"])
    J = np.stack([np.load(f)["J"] for f in files])                 # (heads, dirs, delta, noise, version, ears, 2, 2)
    idx = lambda a, e: int(np.where((az == a) & (el == e))[0][0])
    U = {"az": np.array([1.0, 0.0]), "el": np.array([0.0, 1.0]),
         "oblique60": np.array([np.cos(np.radians(60)), np.sin(np.radians(60))])}
    out = {"heads": [f.stem for f in files], "deltas": deltas, "noise_db": noise, "versions": versions}

    def med(x):
        return float(f"{np.median(x):.3g}")

    tab = {}
    for d, dv in enumerate(deltas):
        for n, nv in enumerate(noise):
            for v, vn in enumerate(versions):
                Jb, Jm = J[:, :, d, n, v, 0], J[:, :, d, n, v, 1] + J[:, :, d, n, v, 2]
                k = f"delta{dv:g}_noise{nv:+g}_{vn}"
                rng_el = range(-30, 76, 15)
                th = {"horizontal_az": {int(a): med(threshold(Jb[:, idx(a, 0)], U["az"])) for a in range(0, 91, 15)},
                      "median_el_front": {int(e): med(threshold(Jb[:, idx(0, e)], U["el"])) for e in rng_el},
                      "median_el_back": {int(e): med(threshold(Jb[:, idx(-180, e)], U["el"])) for e in rng_el},
                      "front_oblique60": med(threshold(Jb[:, idx(0, 0)], U["oblique60"]))}
                f0 = idx(0, 0)
                r = lambda a, b: med(a / b)
                az0 = threshold(Jb[:, f0], U["az"])
                th["ratios"] = {"az45_az0": r(threshold(Jb[:, idx(45, 0)], U["az"]), az0),
                                "az90_az0": r(threshold(Jb[:, idx(90, 0)], U["az"]), az0),
                                "vert_horiz_front": r(threshold(Jb[:, f0], U["el"]), az0),
                                "oblique60_horiz_front": r(threshold(Jb[:, f0], U["oblique60"]), az0)}
                th["monaural_share_front"] = {ax: med(np.einsum("i,hij,j->h", U[ax], Jm[:, f0], U[ax])
                                                      / np.einsum("i,hij,j->h", U[ax], Jb[:, f0], U[ax]))
                                              for ax in ("az", "el")}
                tab[k] = th
    out["cells"] = tab
    (RES / f"{STAGE.name}_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
