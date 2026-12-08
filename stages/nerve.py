"""Definitions shared by the auditory-nerve stage: stimulus, directions, fibres, and the rate-code estimator.

The token is Gaussian noise, 300 ms, 100 Hz - 16 kHz, 10-ms raised-cosine ramps, 60 dB SPL in the free field, with
10 ms of silence before and 40 ms after; tokens are generated in matlab/stage2_direction.m from these parameters. Each
ear signal is the token filtered by the DTF (common transfer function removed), so the level at the ear is the
free-field level times the DTF.
"""
from __future__ import annotations

import numpy as np

from dirinfo import hrtf

FS = hrtf.FS
DUR, RAMP, PRE, POST = 0.3, 0.01, 0.01, 0.04
F_LO, F_HI = 100.0, 16000.0
LEVEL_DB = 60.0
DTF_ATTEN_DB = 20.0                 # attenuation applied by hrtf.hrtf2dtf_log
GAIN_DB = 1.0
DIRECTIONS = [(a, 0.0) for a in range(0, 91, 15)] + [(0.0, e) for e in (-30, -15, 15, 30, 45, 60)]
N_FIBRES = 30000                    # per ear
SR_SHARE = (0.16, 0.23, 0.61)       # low, medium, high spontaneous rate

U = {"az": np.array([1.0, 0.0]), "el": np.array([0.0, 1.0]),
     "oblique60": np.array([np.cos(np.radians(60)), np.sin(np.radians(60))])}


def threshold(J, u):
    """Threshold at d' = 1 (deg) along unit vector u of a 2x2 Fisher matrix in rad^-2."""
    return float(np.degrees((u @ J @ u) ** -0.5))


def schur(J):
    """Azimuth-elevation block of a 3x3 matrix with the log gain removed as a nuisance parameter."""
    return J[:2, :2] - np.outer(J[:2, 2], J[:2, 2]) / J[2, 2]


def derivatives(dc, z):
    """Per-token derivatives (K, 3, ...) of counts dc (K, perturbation, ...) in azimuth, elevation and log gain."""
    s = 2 * np.radians(float(z["delta"].squeeze()))
    g = z["cfg_gain_db"].ravel()
    dlng = (g[5] - g[6]) * np.log(10) / 10
    return np.stack([(dc[:, 0] - dc[:, 1]) / s, (dc[:, 2] - dc[:, 3]) / s, (dc[:, 4] - dc[:, 5]) / dlng], 1)


def _estimate(mu, dmu, K, P):
    """J (3, 3) from tokens mu (M, p), the first K left out of the covariance, and derivatives dmu (K, 3, p).

    The covariance is that of the expected counts over tokens plus the Poisson variance P. The bias from the noise
    in the mean derivative is removed by subtracting tr(S^-1 cov(D)) / K.
    """
    S = np.cov(mu[K:], rowvar=False) + np.diag(P)
    Si = np.linalg.inv(S)
    D = dmu.mean(0)
    R = dmu - D[None]
    return D @ Si @ D.T - np.einsum("kap,pq,kbq->ab", R, Si, R) / (K - 1) / K


def rate_information(mu, dmu, K, n_boot=200, seed=0):
    """Rate-code J (3, 3) over azimuth, elevation and log gain; mu (tokens, p) channel counts, dmu (K, 3, p).

    The remaining bias, from inverting the estimated covariance, is removed by a parametric bootstrap: Gaussian
    tokens with the estimated covariance and derivatives resampled.
    """
    P = mu.mean(0)
    J = _estimate(mu, dmu, K, P)
    St = np.cov(mu[K:], rowvar=False)
    D = dmu.mean(0)
    R = dmu - D[None]
    J_pop = D @ np.linalg.inv(St + np.diag(P)) @ D.T
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(St + 1e-12 * np.trace(St) / len(St) * np.eye(len(St)))
    Jb = np.zeros((n_boot, 3, 3))
    for b in range(n_boot):
        mb = P + rng.standard_normal(mu.shape) @ L.T
        db = D[None] + R[rng.integers(0, K, K)]
        Jb[b] = _estimate(mb, db, K, P)
    return J - (Jb.mean(0) - J_pop)


def rate_code(z, ear):
    """Rate-code J (3, 3) of one direction from the counts written by matlab/stage2_direction.m; ear is "both",
    "left" or "right"."""
    nfib = z["nfib"]
    cnt, dcnt = z["counts"], z["dcounts"]
    K = dcnt.shape[0]
    sl = slice(None) if ear == "both" else slice(0, 1) if ear == "left" else slice(1, 2)
    mu = (cnt * nfib[None, None]).sum(-1)[:, sl].reshape(len(cnt), -1)
    dmu = derivatives((dcnt * nfib[None, None, None]).sum(-1), z)[:, :, sl].reshape(K, 3, -1)
    return rate_information(mu, dmu, K)
