"""Stage 3 summary: thresholds at d'=1 from the Gram matrices and from the exact cue distances along rays.

Medians over heads at the directions of the behavioural data, ratios as medians of per-head ratios, information
shares of the spectral, ILD and ITD cues, over the 34 listeners with each listener's own spectral noise constant
("own") and with 1.25 dB. Agreement of the Fisher thresholds with the exact thresholds over every head, direction and
ray axis, with each listener's own spectral noise, and the cells where they differ by more than a factor of two.
Usage: python -m stages.stage3_summary
Output: results/stage3_sh_summary.json, results/stage3_sh_maps.npz (stage3_ with DTF_FIELD=bary)
"""
from __future__ import annotations

import json

import numpy as np

from dirinfo import field, hrtf, listeners, paths

RES = paths.RESULTS
STAGE = field.results_dir("stage3")
TAG = STAGE.name
SIG_ILD, SIG_ITD = 1.0, 0.569
SIG_MON = ("own", 1.25)
HORIZ = np.arange(0, 91, 15.0)
MEDIAN = np.arange(-30, 61, 15.0)
OBL = np.radians(60.0)
RAYS = {"az": (0, 1), "el": (2, 3), "oblique60": (4, 5)}
U = {"az": np.array([1.0, 0.0]), "el": np.array([0.0, 1.0]), "oblique60": np.array([np.cos(OBL), np.sin(OBL)])}


def crossing(radii, d2):
    """Smallest radius at which d' reaches 1, linear in d' between samples; nan if not reached."""
    d = np.sqrt(d2)
    i = int(np.argmax(d >= 1))
    if d[i] < 1:
        return np.nan
    return radii[0] if i == 0 else float(np.interp(1, d[i - 1:i + 1], radii[i - 1:i + 1]))


def head_thresholds(z, smon):
    sig2 = np.array([smon ** 2, SIG_ILD ** 2, SIG_ITD ** 2])
    G = (z["gram"] / sig2[None, None, :, None, None]).sum(2)                   # dir, delta, 2, 2
    d2 = (z["ray_dq2"] / sig2).sum(-1)                                          # dir, ray, radius
    quad = {k: np.degrees(np.einsum("i,ndij,j->nd", u, G, u) ** -0.5) for k, u in U.items()}
    exact = {k: np.array([np.nanmean([crossing(z["radii"], d2[n, r]) for r in rr]) for n in range(len(d2))])
             for k, rr in RAYS.items()}
    gf = z["gram"] / sig2[None, None, :, None, None]
    share = {k: np.einsum("i,ndfij,j->ndf", u, gf, u) / np.einsum("i,ndij,j->nd", u, G, u)[..., None]
             for k, u in U.items()}
    return quad, exact, share


def summarise(heads):
    out = {}
    own = listeners.sigma_mon()
    for smon in SIG_MON:
        Q, E, S = [], [], []
        for sid in heads:
            z = np.load(STAGE / f"{sid:04d}.npz")
            q, e, s = head_thresholds(z, own[sid] if smon == "own" else smon)
            Q.append(q), E.append(e), S.append(s)
        az, el, deltas = z["az"], z["el"], [float(d) for d in z["deltas"]]
        ix = lambda a, e: int(np.where((az == a) & (el == e))[0][0])
        f0, f45, f90 = ix(0, 0), ix(45, 0), ix(90, 0)
        cell = {}
        for di, dl in enumerate(deltas + ["exact"]):
            get = (lambda r, k, n: r[k][n, di]) if dl != "exact" else (lambda r, k, n: r[k][n])
            R = Q if dl != "exact" else E
            def med(k, n):
                return float(np.nanmedian([get(r, k, n) for r in R]))

            c = {"horizontal_az": {str(int(a)): med("az", ix(a, 0)) for a in HORIZ},
                 "median_el_front": {str(int(e)): med("el", ix(0, e)) for e in MEDIAN},
                 "front_oblique60": med("oblique60", f0)}
            per = np.array([[get(r, "az", f0), get(r, "az", f45), get(r, "az", f90), get(r, "el", f0),
                             get(r, "oblique60", f0)] for r in R])
            c["ratios"] = {"az45_az0": float(np.nanmedian(per[:, 1] / per[:, 0])),
                           "az90_az0": float(np.nanmedian(per[:, 2] / per[:, 0])),
                           "vertical_horizontal_front": float(np.nanmedian(per[:, 3] / per[:, 0])),
                           "oblique60_horizontal_front": float(np.nanmedian(per[:, 4] / per[:, 0]))}
            c["iqr_front"] = {"az": np.nanpercentile(per[:, 0], [25, 75]).tolist(),
                              "el": np.nanpercentile(per[:, 3], [25, 75]).tolist()}
            if dl != "exact":
                c["shares_spectral_ild_itd"] = {
                    f"{name},{k}": np.median([s[k][n, di] for s in S], 0).tolist()
                    for name, n in (("0,0", f0), ("90,0", f90)) for k in ("az", "el")}
            cell[f"delta{dl:g}" if dl != "exact" else "exact"] = c
        out["smon_own" if smon == "own" else f"smon{smon:g}"] = cell
    return out


def agreement(heads, di=1, factor=2.0):
    """Ratio of Fisher to exact thresholds at the middle delta over heads, directions and ray axes; cells outside
    [1 / factor, factor]."""
    own = listeners.sigma_mon()
    ratios, cells = [], []
    for sid in heads:
        z = np.load(STAGE / f"{sid:04d}.npz")
        q, e, _ = head_thresholds(z, own[sid])
        for k in RAYS:
            r = q[k][:, di] / e[k]
            ratios.append(r[np.isfinite(r)])
            for n in np.where((r < 1 / factor) | (r > factor))[0]:
                cells.append({"head": int(sid), "az": float(z["az"][n]), "el": float(z["el"][n]), "axis": k,
                              "fisher_deg": float(q[k][n, di]), "exact_deg": float(e[k][n])})
    r = np.concatenate(ratios)
    return {"delta": float(z["deltas"][di]), "smon": "own", "n": int(r.size),
            "ratio_percentiles": {str(p): float(np.percentile(r, p)) for p in (1, 5, 25, 50, 75, 95, 99)},
            "factor": factor, "n_outside": len(cells), "outside": cells}


def maps(heads, di=1):
    """Median threshold maps at the middle delta and from the exact contour, each listener's own spectral noise."""
    own = listeners.sigma_mon()
    Q, E = [], []
    for sid in heads:
        z = np.load(STAGE / f"{sid:04d}.npz")
        q, e, _ = head_thresholds(z, own[sid])
        Q.append(np.stack([q["az"][:, di], q["el"][:, di]])), E.append(np.stack([e["az"], e["el"]]))
    np.savez(RES / f"{TAG}_maps.npz", az=z["az"], el=z["el"], quad=np.nanmedian(Q, 0), exact=np.nanmedian(E, 0),
             smon="own", delta=float(z["deltas"][di]), n_heads=len(heads))


def main():
    heads = list(hrtf.LISTENERS_34)
    assert all((STAGE / f"{s:04d}.npz").exists() for s in heads)
    summary = {"n_heads": len(heads), "all": summarise(heads), "fisher_vs_exact": agreement(heads)}
    (RES / f"{TAG}_summary.json").write_text(json.dumps(summary, indent=1))
    maps(heads)


if __name__ == "__main__":
    main()
