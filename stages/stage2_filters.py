"""Ear filters and nerve channels of each head for the auditory-nerve stage (matlab/stage2_direction.m).

Per head, the DTFs at each direction of nerve.DIRECTIONS and its perturbations: none; +-delta in azimuth (arc
length) and in elevation; +-1 dB in level. Channels: CFs spaced at 1 ERB from 125 Hz to 20 kHz, each standing for
the fibres of its stretch of the cochlea under the human place map, split by spontaneous rate. The stimulus
parameters are written with the filters.
Usage: python -m stages.stage2_filters [heads (SONICOM ids), default the six of the paper]
Output: results/stage2_sh/filters/<sid>.mat
"""
from __future__ import annotations

import sys

import numpy as np
from scipy import io

from dirinfo import auditory as aud
from dirinfo import field, hrtf
from dirinfo.interp import unit
from stages import nerve

OUT = field.results_dir("stage2/filters")
HEADS = (1, 3, 5, 6, 15, 31)
DELTA = 1.0 if field.KIND == "sh" else 5.0
CF_SPACING_ERB = 1.0


def configurations():
    """(arc azimuth shift deg, elevation shift deg, gain dB): centre, az+, az-, el+, el-, gain+, gain-."""
    d, g = DELTA, nerve.GAIN_DB
    return np.array([(0, 0, 0), (d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, g), (0, 0, -g)], float)


def channels():
    """CFs (Hz) and fibres per channel and spontaneous-rate class (C, 3)."""
    h = CF_SPACING_ERB / 2
    e = np.arange(aud.freqtoerb(125.0), aud.freqtoerb(20000.0) + 1e-9, CF_SPACING_ERB)
    edges = aud.erbtofreq(np.concatenate([[e[0] - h], e + h]))
    share = np.diff(aud.greenwood_place(edges))
    return aud.erbtofreq(e), nerve.N_FIBRES * share[:, None] * np.array(nerve.SR_SHARE)[None, :]


def head(sid: int):
    I = field.make(sid)
    cfg = configurations()
    ir = np.zeros((len(nerve.DIRECTIONS), len(cfg), 2, hrtf.NFFT), np.float32)
    for k, (az, el) in enumerate(nerve.DIRECTIONS):
        d = unit(az + cfg[:, 0] / np.cos(np.radians(el)), el + cfg[:, 1])
        H = I(d) * 10 ** (nerve.DTF_ATTEN_DB / 20) * 10 ** (cfg[:, 2] / 20)[:, None, None]
        ir[k] = np.fft.irfft(H, hrtf.NFFT, axis=-1)
    cf, nfib = channels()
    OUT.mkdir(parents=True, exist_ok=True)
    io.savemat(OUT / f"{sid:04d}.mat", {
        "ir": ir, "fs": nerve.FS, "az": np.array([a for a, _ in nerve.DIRECTIONS], float),
        "el": np.array([e for _, e in nerve.DIRECTIONS], float), "cfg_daz": cfg[:, 0], "cfg_del": cfg[:, 1],
        "cfg_gain_db": cfg[:, 2], "delta": DELTA, "cf": cf, "nfib": nfib,
        "dur": nerve.DUR, "ramp": nerve.RAMP, "pre": nerve.PRE, "post": nerve.POST,
        "f_lo": nerve.F_LO, "f_hi": nerve.F_HI,
        "level_db": nerve.LEVEL_DB}, do_compression=True)
    return sid


def main(heads):
    for sid in heads:
        if not (OUT / f"{sid:04d}.mat").exists():
            print(head(sid), flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or HEADS)
