"""Frequency and level discrimination of tones (Heinz, Colburn and Carney, 2001) with the periphery model of
Verhulst et al. (2018), as matlab/check_heinz2001.m does with the Zilany et al. (2014) model: high-spontaneous-rate
fibres only, 60 CFs from 125 Hz to 10 kHz uniform on the human cochlear map (Greenwood, 1990), 12,200 fibres shared
equally, 7 spikes/s added to every rate, window from onset to 25 ms after offset. JNDs at d' = 1 from all-information
(r(t)) and rate-place (mean rate) Fisher information. Frequency: 40 dB SPL, 200 ms, tones at the model's section CFs.
Level: 970 Hz, 500 ms. 20-ms ramps. Central differences of 0.1 Hz and 0.01 dB.
Usage: python -m stages.heinz2001_verhulst [--workers N]
Output: results/heinz2001_verhulst.json
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from dirinfo import paths, verhulst

TARGETS = (250, 487, 970, 1951, 3000, 4000, 6803, 10000)
LEVELS = (20, 30, 40, 60, 80)
N_FIB = 12200
STEP_HZ = 0.1
STEP_DB = 0.01


def greenwood_cfs(n=60, lo=125.0, hi=10000.0):
    x = np.linspace(np.log10(lo / 165.4 + 0.88), np.log10(hi / 165.4 + 0.88), n)
    return 165.4 * (10 ** x - 0.88)


def tone(f, level, dur):
    fs = verhulst.FS
    ramp = 0.02
    n = round((dur + ramp) * fs)
    x = np.sqrt(2) * 20e-6 * 10 ** (level / 20) * np.sin(2 * np.pi * f * np.arange(n) / fs)
    r = round(ramp * fs)
    w = np.ones(n)
    w[:r] = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    w[-r:] = w[:r][::-1]
    return np.r_[x * w, np.zeros(round(0.025 * fs))]


def high_sr(args):
    f, level, dur, cf = args
    r, _ = verhulst.an_rates(tone(f, level, dur), cf)
    return r[2]


def jnd(r_minus, r0, r_plus, step):
    dr = (r_plus - r_minus) / (2 * step)
    r0 = r0 + 7
    fs = verhulst.FS_AN
    nfib = N_FIB / len(r0)
    T = r0.shape[1] / fs
    ai = (nfib * np.sum(dr ** 2 / r0) / fs) ** -0.5
    rp = (nfib * T * np.sum(dr.mean(1) ** 2 / r0.mean(1))) ** -0.5
    return float(ai), float(rp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    verhulst.load()
    cf_req = greenwood_cfs()
    _, cf = verhulst.an_rates(np.zeros(1000), cf_req)            # CFs of the sections used
    f_tone = [float(cf[np.argmin(abs(cf - f))]) for f in TARGETS]
    f_lev = float(cf[np.argmin(abs(cf - 970))])
    jobs = [(f + d, 40.0, 0.2, cf_req) for f in f_tone for d in (-STEP_HZ, 0, STEP_HZ)]
    jobs += [(f_lev, L + d, 0.5, cf_req) for L in LEVELS for d in (-STEP_DB, 0, STEP_DB)]
    with Pool(a.workers, verhulst.load) as pool:
        r = pool.map(high_sr, jobs, chunksize=1)
    out = {"cf": cf.tolist(), "frequency": [], "level": []}
    for k, f in enumerate(f_tone):
        ai, rp = jnd(*r[3 * k:3 * k + 3], STEP_HZ)
        out["frequency"].append({"f_hz": f, "all_information_hz": ai, "rate_place_hz": rp,
                                 "all_information_weber": ai / f, "rate_place_weber": rp / f})
        print(f"f {f:.0f} Hz: AI {ai:.3g} Hz, RP {rp:.3g} Hz ({100 * rp / f:.2f}%)")
    n = 3 * len(f_tone)
    for k, L in enumerate(LEVELS):
        ai, rp = jnd(*r[n + 3 * k:n + 3 * k + 3], STEP_DB)
        out["level"].append({"level_db": L, "f_hz": f_lev, "all_information_db": ai, "rate_place_db": rp})
        print(f"L {L} dB: AI {ai:.3g} dB, RP {rp:.3g} dB")
    with open(paths.results("heinz2001_verhulst.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
