"""Response covariance C of the localisation observer against J_obs^-1 (Table 4 of the paper), by region.

Per head and direction: variance ratios along the tangent axes, extreme generalised eigenvalues of C relative to
J_obs^-1 and to the biased bound A J_obs^-1 A^T, the elevation element of A, the eigenvalues with the listener's motor
scatter added to both (sigma_motor^2 I), axis ratios and the angle between the long axes, and the fraction of local
responses. Medians per region, for MAP and ML responses; then the biased-bound comparison by fraction of local
responses.
Usage: python -m observer.observer_table [results folder, default observer]
"""
import json
import sys

import numpy as np

from dirinfo import paths

R2D = 180 / np.pi
COLUMNS = ("vaz", "vel", "eg0", "eg1", "eb0", "A2az", "A2el", "egm0", "egm1", "anC", "anG", "dor", "loc")


def axes(M):
    """Semi-axes (long, short) and orientation (deg, mod 180) of a 2x2 covariance."""
    w, v = np.linalg.eigh(M)
    return np.sqrt(w[::-1]), np.degrees(np.arctan2(v[1, -1], v[0, -1])) % 180


def gen_eig(P, Q):
    """Sorted eigenvalues of P^-1 Q (NaN where P is undefined)."""
    if not np.all(np.isfinite(P)):
        return np.full(2, np.nan)
    return np.sort(np.linalg.eigvals(np.linalg.solve(P, Q)).real)


def rows(folder):
    out = []
    for f in sorted(folder.glob("P*.npz")):
        d = np.load(f)
        azel = d["azel"]
        sm2 = json.loads(str(d["params"]))["sigma_motor"] ** 2
        for est in ("map", "ml"):
            for i in range(len(azel)):
                gi = np.linalg.inv(d["g"][i]) * R2D ** 2
                C = d[f"C_{est}"][i]
                if not np.all(np.isfinite(C)):
                    continue
                A1, A2 = d[f"A_{est}"][0, i], d[f"A_{est}"][1, i]
                e_g, e_b = gen_eig(gi, C), gen_eig(A2 @ gi @ A2.T, C)
                e_gm = gen_eig(gi + sm2 * np.eye(2), C + sm2 * np.eye(2))
                (c1, c2), oc = axes(C)
                (g1, g2), og = axes(gi)
                out.append(dict(sid=int(d["subject"]), est=est, az=azel[i, 0], el=azel[i, 1],
                                eg0=e_g[0], eg1=e_g[1], eb0=e_b[0], eb1=e_b[1], egm0=e_gm[0], egm1=e_gm[1],
                                anC=c1 / c2, anG=g1 / g2, dor=abs((oc - og + 90) % 180 - 90),
                                vaz=C[0, 0] / gi[0, 0], vel=C[1, 1] / gi[1, 1], A1az=A1[0, 0], A1el=A1[1, 1],
                                A2az=A2[0, 0], A2el=A2[1, 1], loc=d[f"local_{est}"][i, 0]))
    return {k: np.array([r[k] for r in out]) for k in out[0]}


def regions(T):
    lat = np.abs(((T["az"] + 180) % 360) - 180)
    el = T["el"]
    return [("all", np.ones(len(lat), bool)),
            ("front |az|<=30, el 0", (lat <= 30) & (el == 0)),
            ("side 60-120, el 0", (lat >= 60) & (lat <= 120) & (el == 0)),
            ("rear >=150, el 0", (lat >= 150) & (el == 0)),
            ("el -20", el == -20), ("el 20", el == 20), ("el 45", el == 45)]


def main(folder):
    T = rows(folder)
    print(f"{len(set(T['sid']))} heads")
    head = (f"{'region':22s} {'n':>5s} | {'var az':>6s} {'el':>5s} | {'C/J^-1 min / max':>16s} {'<1':>5s} | "
            f"{'C/AJA min':>9s} {'<1':>5s} | {'A az':>5s} {'A el':>5s} | {'+motor min/max':>14s} | "
            f"{'axis ratio C/J':>14s} {'angle':>5s} | {'local':>5s}")
    for est in ("map", "ml"):
        print(f"\n{est.upper()}\n{head}")
        for name, m in regions(T):
            s = m & (T["est"] == est)
            md = {k: np.nanmedian(T[k][s]) for k in COLUMNS}

            def below(k):
                x = T[k][s]
                return np.mean(x[np.isfinite(x)] < 1)

            print(f"{name:22s} {s.sum():5d} | {md['vaz']:6.2f} {md['vel']:5.2f} | {md['eg0']:7.2f} / {md['eg1']:6.2f} "
                  f"{below('eg0'):5.2f} | {md['eb0']:9.2f} {below('eb0'):5.2f} | {md['A2az']:5.2f} {md['A2el']:5.2f} | "
                  f"{md['egm0']:6.2f} / {md['egm1']:5.2f} | {md['anC']:6.1f} / {md['anG']:5.1f} {md['dor']:5.0f} | "
                  f"{md['loc']:5.2f}")
    print()
    s = T["est"] == "map"
    for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)):
        x = T["eb0"][s & (T["loc"] >= lo) & (T["loc"] < hi)]
        x = x[np.isfinite(x)]
        print(f"local {lo:.2f}-{hi:.2f}: n={len(x):4d}  C vs AJA min {np.median(x):.2f}  below 1 {np.mean(x < 1):.2f}"
              f"  below 0.8 {np.mean(x < 0.8):.2f}")


if __name__ == "__main__":
    main(paths.results(sys.argv[1] if len(sys.argv) > 1 else "observer"))
