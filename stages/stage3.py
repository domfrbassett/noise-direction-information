"""Stage 3: Fisher information of the localisation cues over azimuth and elevation.

Cues of the model of Barumerli et al. (2023) from the DTF field of stages 1 and 2: positive
spectral gradients of 1-ERB gammatone band levels from 0.7 to 16 kHz, broadband ILD, and the MaxIACCe ITD on the
JND scale of Reijniers et al. (2014), its correlation peak located by parabolic interpolation. Derivatives by central
differences over +-delta, as stage 1. Saved per cue family (spectral, ILD, ITD) so the noise constants are applied
afterwards: the Gram matrices sum_q j_q j_q^T, and along rays from each direction (azimuth, elevation and the 60 deg
oblique, both signs) the squared cue distances from the centre, which give the exact d'=1 thresholds.
Usage: python -m stages.stage3 [workers] [heads: 34 | 12 | all]
Output: results/stage3_sh/<sid>.npz (results/stage3/ with DTF_FIELD=bary)
"""
from __future__ import annotations

import math
import sys

import numpy as np
from scipy import signal

from dirinfo import auditory as aud
from dirinfo import hrtf, parallel
from dirinfo import field
from dirinfo.interp import unit

OUT = field.results_dir("stage3")
FS = hrtf.FS
NT = 2400                                  # samples analysed (50 ms)
DELTAS = (0.5, 1.0, 2.0) if field.KIND == "sh" else (2.5, 5.0, 10.0)
AZ = np.arange(-180, 180, 15.0)
EL = np.arange(-30, 76, 15.0)
RAY_DEG = (0.0, 180.0, 90.0, 270.0, 60.0, 240.0)     # tangent-plane angle from increasing azimuth
RADII = np.geomspace(0.2, 30.0, 36)
CHUNK = 96
FAMILIES = ("spectral", "ild", "itd")


def erb_centres(flow=700.0, fhigh=16000.0):
    lo, hi = aud.freqtoerb(np.array([flow, fhigh]))
    n = int(math.floor(hi - lo))
    return aud.erbtofreq(lo + np.arange(n + 1) + (hi - lo - n) / 2)


FC = erb_centres()
DG = int(round(np.mean(aud.audfiltbw(FC)[1:] / np.diff(FC))))
BUTTER = signal.butter(10, 3000 / (FS / 2))


def gammatone_levels(x):
    """Band levels (dB) of x (..., time): 4th-order all-pole gammatone, rms of the square-rooted half-wave output."""
    n = 4
    betamul = math.factorial(n - 1) ** 2 / (math.pi * math.factorial(2 * n - 2) * 2 ** (-(2 * n - 2)))
    out = np.empty(x.shape[:-1] + (len(FC),))
    xc = x.astype(complex)
    for i, (f0, bt) in enumerate(zip(FC, betamul * aud.audfiltbw(FC))):
        at = np.exp(-2 * np.pi * bt / FS - 1j * 2 * np.pi * f0 / FS)
        a = np.poly(np.full(n, at))
        b = (1 - np.exp(-2 * np.pi * bt / FS)) ** n
        y = 2 * np.real(signal.lfilter([b], a, xc, axis=-1))
        out[..., i] = 20 * np.log10(np.sqrt(np.mean(np.maximum(y, 0), axis=-1)))
    return out


def maxiacce_itd(x):
    """ITD (s) of x (n, 2, time): peak of the cross-correlation of the 3 kHz low-passed envelopes."""
    env = np.abs(signal.hilbert(signal.lfilter(*BUTTER, x, axis=-1), axis=-1))
    ns = env.shape[-1]
    nf = 2 * ns
    cc = np.fft.irfft(np.fft.rfft(env[:, 0], nf) * np.conj(np.fft.rfft(env[:, 1], nf)), nf)
    cc = np.concatenate([cc[:, -(ns - 1):], cc[:, :ns]], axis=1)          # lags -(ns-1) .. ns-1
    k = np.argmax(np.abs(cc), axis=1)
    k = np.clip(k, 1, cc.shape[1] - 2)
    y0, y1, y2 = (np.abs(cc[np.arange(len(k)), k + o]) for o in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    frac = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1), 0.0)
    return (k + frac - (ns - 1)) / FS


def transform_itd(tau):
    a, b = 32.5e-6, 0.095
    return np.sign(tau) * np.log(1 + b * np.abs(tau) / a) / b


def cues(I, d):
    """Cue vectors (n, M) at unit vectors d (n, 3): spectral gradients of both ears, ILD, ITD."""
    out = []
    for i in range(0, len(d), CHUNK):
        x = np.fft.irfft(I(d[i:i + CHUNK]), n=hrtf.NFFT, axis=-1)[..., :NT]
        lev = gammatone_levels(x)
        pge = np.maximum(lev[..., DG:] - lev[..., :-DG], 0)
        rms = np.sqrt(np.mean(x ** 2, axis=-1))
        ild = 20 * np.log10(rms[:, 0] / rms[:, 1])
        out.append(np.column_stack([pge[:, 0], pge[:, 1], ild, transform_itd(maxiacce_itd(x))]))
    return np.concatenate(out)


def family_slices(m):
    return (slice(0, m - 2), slice(m - 2, m - 1), slice(m - 1, m))


def head(sid):
    I = field.make(sid)
    az, el = np.meshgrid(AZ, EL, indexing="ij")
    az, el = az.ravel(), el.ravel()
    nd = len(az)
    q0 = cues(I, unit(az, el))
    fam = family_slices(q0.shape[1])
    gram = np.zeros((nd, len(DELTAS), len(FAMILIES), 2, 2))
    for a, dl in enumerate(DELTAS):
        da = dl / np.cos(np.radians(el))
        pts = np.concatenate([unit(az + da, el), unit(az - da, el), unit(az, el + dl), unit(az, el - dl)])
        q = cues(I, pts).reshape(4, nd, -1)
        st = 2 * np.radians(dl)
        J = np.stack([(q[0] - q[1]) / st, (q[2] - q[3]) / st], -1)                # (dir, cue, 2), per radian
        for k, s in enumerate(fam):
            gram[:, a, k] = np.einsum("nqi,nqj->nij", J[:, s], J[:, s])
    phi = np.radians(RAY_DEG)
    t = RADII[None, :, None] * np.stack([np.cos(phi), np.sin(phi)], -1)[:, None, :]  # (ray, radius, 2) deg
    pa = az[:, None, None] + t[None, ..., 0] / np.cos(np.radians(el))[:, None, None]
    pe = el[:, None, None] + t[None, ..., 1]
    q = cues(I, unit(pa.ravel(), pe.ravel())).reshape(nd, len(RAY_DEG), len(RADII), -1)
    dq2 = np.stack([np.sum((q[..., s] - q0[:, None, None, s]) ** 2, -1) for s in fam], -1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{sid:04d}.npz", gram=gram, ray_dq2=dq2, q0=q0, az=az, el=el, deltas=DELTAS, families=FAMILIES,
             ray_deg=RAY_DEG, radii=RADII, fc=FC, dg=DG)
    return sid


def main(workers, heads):
    subjects = {"12": hrtf.HEADS_12, "34": hrtf.LISTENERS_34}.get(heads) or hrtf.subjects()
    todo = [s for s in subjects if not (OUT / f"{s:04d}.npz").exists()]
    for sid in parallel.imap(head, todo, workers, ordered=False):
        print(sid, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2, sys.argv[2] if len(sys.argv) > 2 else "34")
