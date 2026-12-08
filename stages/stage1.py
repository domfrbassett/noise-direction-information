"""Stage 1: Fisher information of the ear signals over azimuth and elevation.

The two ear signals are a Gaussian noise source through the interpolated DTFs plus internal noise, independent
between ears; per Fourier bin a circular complex Gaussian vector with covariance C = S h h^H + diag(N). The
information is sum_k tr(C^-1 dC_i C^-1 dC_j), evaluated on the DTF frequency grid and scaled by T df.
Each ear filter is a delay and a residual; both are differentiated by central differences over +-delta in local
orthonormal angular coordinates, and dC = S (dh h^H + h dh^H).

Internal noise per ear: its power in one ERB equals the ISO 389-7 free-field threshold times the ERB-averaged
frontal DTF power of that ear, so a frontal tone at threshold is at 0 dB SNR in its ERB. The common transfer
function cancels from the information.

Versions: source spectrum known; overall level roved (flat prior); overall level roved and the gain of each
1-ERB band roved with a Gaussian prior of sd sigma dB (Bayesian information). Each for both ears and each ear.
Also the known-spectrum information per 1-ERB band at the middle delta and the nominal noise floor.
Usage: python -m stages.stage1 [workers] [heads: 34 | 12 | all]
Output: results/stage1_sh/<sid>.npz (results/stage1/ with DTF_FIELD=bary)
"""
from __future__ import annotations

import sys

import numpy as np

from dirinfo import auditory as aud
from dirinfo import hrtf, parallel
from dirinfo import field
from dirinfo.interp import parts, unit

OUT = field.results_dir("stage1")
T = 0.3
F_LO, F_HI = 100.0, 16000.0
LEVEL_DB = 60.0
DELTAS = (0.5, 1.0, 2.0) if field.KIND == "sh" else (2.5, 5.0, 10.0)
NOISE_DB = (-10.0, 0.0, 10.0)
SIGMAS_DB = (5.0, 10.0, 20.0)
VERSIONS = ("known", "level") + tuple(f"spectrum{s:g}" for s in SIGMAS_DB)
EARS = ("both", "left", "right")
AZ = np.arange(-180, 180, 15.0)
EL = np.arange(-30, 76, 15.0)

# ISO 389-7:2005, free field, frontal incidence (Hz, dB SPL)
ISO_F = np.array([20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 750, 800, 1000,
                  1250, 1500, 1600, 2000, 2500, 3000, 3150, 4000, 5000, 6000, 6300, 8000, 9000, 10000, 11200,
                  12500, 14000, 16000, 18000])
ISO_DB = np.array([78.1, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0,
                   2.4, 2.2, 2.4, 3.5, 2.4, 1.7, -1.3, -4.2, -5.8, -6.0, -5.4, -1.5, 4.3, 6.0, 12.6, 13.9, 13.9,
                   13.0, 12.3, 18.4, 40.2, 73.2])


def threshold_db(f):
    return np.interp(np.log(np.maximum(f, ISO_F[0])), np.log(ISO_F), ISO_DB)


def erb_average(f, p):
    """Power p (..., F) averaged over one ERB centred at each frequency."""
    bw = aud.audfiltbw(f)
    c = np.concatenate([np.zeros(p.shape[:-1] + (1,)), np.cumsum(p, -1)], -1)
    lo = np.searchsorted(f, f - bw / 2)
    hi = np.searchsorted(f, f + bw / 2, side="right")
    return (c[..., hi] - c[..., lo]) / (hi - lo)


def noise_floor(f, h_front):
    """Internal noise PSD per ear (2, F), re p0^2/Hz."""
    return 10 ** (threshold_db(f) / 10) / aud.audfiltbw(f) * erb_average(f, np.abs(h_front) ** 2)


def band_edges(f):
    """Lower edge (Hz) of each band of band_index."""
    b = band_index(f)
    return np.array([f[b == i].min() for i in range(b.max() + 1)])


def band_index(f):
    e = aud.freqtoerb(f)
    return np.floor(e - e[0]).astype(int)


def information(h0, dh, S, N, band, weight, per_band=False):
    """Fisher matrices (versions, 2, 2); h0 (E, F) ear filters, dh their derivatives per angle, E = 1 or 2.

    With per_band, also the known-spectrum matrices per band (bands, 2, 2).
    """
    hh = h0.T[:, :, None] * h0.T.conj()[:, None, :]
    C = S[:, None, None] * hh + N.T[:, :, None] * np.eye(len(N))
    Ci = np.linalg.inv(C)
    dC = []
    for d in dh:
        X = d.T[:, :, None] * h0.T.conj()[:, None, :]
        dC.append(S[:, None, None] * (X + X.conj().transpose(0, 2, 1)))
    dC.append(S[:, None, None] * hh)                                       # d/d ln(gain)
    M = [Ci @ d for d in dC]
    n = len(M)
    G = np.empty((n, n, len(S)))
    for i in range(n):
        for j in range(i, n):
            G[i, j] = G[j, i] = np.einsum("fab,fba->f", M[i], M[j]).real * weight
    Jkn = G[:2, :2].sum(-1)
    out = [Jkn]
    Jgg = G[2, 2].sum()
    out.append(Jkn - np.outer(G[:2, 2].sum(-1), G[:2, 2].sum(-1)) / Jgg)
    nb = band.max() + 1
    Gb = np.stack([np.bincount(band, w, nb) for w in (G[0, 2], G[1, 2], G[2, 2])])   # (3, bands)
    for sig in SIGMAS_DB:
        pri = 1 / (sig * np.log(10) / 10) ** 2
        A = np.zeros((1 + nb, 1 + nb))
        A[0, 0] = Jgg
        A[0, 1:] = A[1:, 0] = Gb[2]
        A[1:, 1:] = np.diag(Gb[2] + pri)
        B = np.column_stack([Gb[:2].sum(1), Gb[:2]])
        out.append(Jkn - B @ np.linalg.solve(A, B.T))
    if per_band:
        Jb = np.stack([[np.bincount(band, G[i, j], nb) for j in range(2)] for i in range(2)])
        return np.stack(out), Jb.transpose(2, 0, 1)
    return np.stack(out)


def filters(I, d, m, f):
    r, t = parts(I, d, m)
    return r * np.exp(-2j * np.pi * f * t[..., None]), r, t


def head(sid):
    I = field.make(sid)
    f = I.f
    m = (f >= F_LO) & (f <= F_HI)
    fb, df = f[m], f[1] - f[0]
    weight = np.full(m.sum(), T * df)
    band = band_index(fb)
    S = np.full(m.sum(), 10 ** (LEVEL_DB / 10) / (F_HI - F_LO))
    N0 = noise_floor(f, I(unit(0.0, 0.0)[None])[0])[:, m]
    az, el = np.meshgrid(AZ, EL, indexing="ij")
    az, el = az.ravel(), el.ravel()
    J = np.zeros((len(az), len(DELTAS), len(NOISE_DB), len(VERSIONS), len(EARS), 2, 2))
    Jband = np.zeros((len(az), band.max() + 1, len(EARS), 2, 2))
    H0, R0, T0 = filters(I, unit(az, el), m, fb)
    ph = np.exp(-2j * np.pi * fb * T0[..., None])
    for a, d in enumerate(DELTAS):
        da = d / np.cos(np.radians(el))
        dH = []
        for p, q in ((unit(az + da, el), unit(az - da, el)), (unit(az, el + d), unit(az, el - d))):
            (rp, tp), (rq, tq) = parts(I, p, m), parts(I, q, m)
            st = 2 * np.radians(d)
            dH.append(((rp - rq) / st - 2j * np.pi * fb * R0 * ((tp - tq) / st)[..., None]) * ph)
        for n, nd in enumerate(NOISE_DB):
            N = N0 * 10 ** (nd / 10)
            for k in range(len(az)):
                for e, ears in enumerate(([0, 1], [0], [1])):
                    nominal = d == DELTAS[1] and nd == 0.0
                    r = information(H0[k][ears], [dH[0][k][ears], dH[1][k][ears]], S, N[ears], band, weight,
                                    per_band=nominal)
                    if nominal:
                        J[k, a, n, :, e], Jband[k, :, e] = r
                    else:
                        J[k, a, n, :, e] = r
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{sid:04d}.npz", J=J, Jband=Jband, band_lo_hz=band_edges(fb), az=az, el=el, deltas=DELTAS,
             noise_db=NOISE_DB, versions=VERSIONS, ears=EARS)
    return sid


def main(workers, heads):
    subjects = {"12": hrtf.HEADS_12, "34": hrtf.LISTENERS_34}.get(heads) or hrtf.subjects()
    todo = [s for s in subjects if not (OUT / f"{s:04d}.npz").exists()]
    for sid in parallel.imap(head, todo, workers, ordered=False):
        print(sid, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2, sys.argv[2] if len(sys.argv) > 2 else "34")
