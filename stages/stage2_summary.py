"""Summary of the auditory-nerve stage with the token unknown: rate code, timing code and both.

Rate code: channel counts in the steady window (60-300 ms), Gaussian over tokens (nerve.rate_code). Timing code: the
spectral information of the channel spike trains from 16 Hz to 6 kHz (matlab/stage2_fisher.m, halves crossed). The two
are added, the mean and the spectrum of a stationary Gaussian process being asymptotically independent, and the source
level is removed by the Schur complement. Also: the spectral information with the covariance from each half of the
tokens (bias from inverting it), same-half against crossed derivatives (bias from their noise), shares by frequency
region, and each ear alone. Medians over heads.
Usage: python -m stages.stage2_summary [spectra folder under results/, default stage2_sh/spectra_nder40]
Output: results/<folder, '/' replaced by '_'>_summary.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from scipy import io

from dirinfo import paths
from stages.nerve import U, rate_code, schur, threshold

RES = paths.RESULTS
REGIONS = ((0, 1500), (1500, 3000), (3000, 6001))


def main(src="stage2_sh/spectra_nder40"):
    files = sorted(f for f in (RES / src).glob("*.mat") if f.stem.count("_") == 1)
    assert files and not any(f.stem.startswith("0203") for f in files)
    rows = defaultdict(lambda: defaultdict(dict))
    checks = defaultdict(list)
    for f in files:
        sid, _ = f.stem.split("_")
        z = io.loadmat(f)
        key = f"{float(z['az'].squeeze()):g},{float(z['el'].squeeze()):g}"
        flo = z["freq_lo"].ravel()
        for ear in ("both", "left"):
            Jr = rate_code(z, ear)
            Js = z[f"Jx_{ear}_all"].sum(0)
            rows[f"rate_{ear}"][key][sid] = schur(Jr)
            rows[f"timing_{ear}"][key][sid] = schur(Js)
            rows[f"rate_and_timing_{ear}"][key][sid] = schur(Jr + Js)
        Jb = z["Jx_both_all"]
        tot = np.diag(Jb.sum(0))[:2]
        for lo, hi in REGIONS:
            m = (flo >= lo) & (flo < hi)
            checks[f"share_{lo}_{hi}_{key}"].append((np.diag(Jb[m].sum(0))[:2] / tot).tolist())
        for h in ("h1", "h2"):
            checks[f"cov_{h}_over_all_{key}"].append(
                (np.diag(z[f"Jx_both_{h}"].sum(0))[:2] / tot).tolist())
        checks[f"samehalf_over_crossed_{key}"].append(
            (np.diag((z["J1_both_all"] + z["J2_both_all"]).sum(0))[:2] / 2 / tot).tolist())
    out = {"heads": sorted({f.stem.split("_")[0] for f in files}), "cells": {},
           "checks": {k: np.round(np.median(np.array(v), 0), 3).tolist() for k, v in checks.items()}}
    for name, byd in rows.items():
        c = {k: {ax: float(f"{np.median([threshold(J, U[ax]) for J in v.values()]):.3g}") for ax in U}
             for k, v in byd.items()}
        front = byd.get("0,0", {})
        if front:
            def ratio(k, ax):
                r = [threshold(byd[k][s], U[ax]) / threshold(front[s], U["az"]) for s in front]
                return float(f"{np.median(r):.3g}")
            c["ratios"] = {"az45_az0": ratio("45,0", "az") if "45,0" in byd else None,
                           "az90_az0": ratio("90,0", "az") if "90,0" in byd else None,
                           "vert_horiz_front": ratio("0,0", "el"), "oblique60_horiz_front": ratio("0,0", "oblique60")}
        out["cells"][name] = c
    (RES / f"{src.replace('/', '_')}_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
