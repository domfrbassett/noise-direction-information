"""The localisation observer of Barumerli et al. (2023) with positive spectral gradients: its cue field, tangent-plane
geometry on the sphere, and the selection of local responses.

Directions are unit vectors (x front, y left, z up). Tangent coordinates at a direction r are angles along increasing
azimuth and elevation, from the basis u1 = z x r / |z x r|, u2 = r x u1.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import spharpy as sy
from bayesian_listener import resample as rs

from . import listeners, paths
from .pge import BAND, Listener, sigma_to_kappa
from .shfield import fibonacci, sh_real

SIGMA_ITD, SIGMA_ILD = 0.569, 1.0
N_SH = 44           # order of the observer's cue field (SHMAX)
REG = 1e-2          # its Tikhonov regularisation
FD = 0.5            # deg, central-difference step for the Jacobian of the cue field
LOCAL = 45.0        # deg, great-circle limit of local responses
POLAR_LAT = 80.0    # deg, |lateral angle| above which polar errors are not evaluated
PATCH_K = 5.0       # half-width of the dense template patch, in threshold standard deviations
PATCH_H = 0.1       # its spacing, in threshold standard deviations
FINE = 12000        # templates on the global Fibonacci grid
BLOCK = 500         # simulated trials per likelihood block

__all__ = ["BAND", "fibonacci", "sigma_to_kappa"]


def grid_directions():
    """The 96 simulated directions (15-deg azimuth grid at -20, 0, 20 and 45 deg elevation): unit vectors and
    (azimuth, elevation) in degrees."""
    az, el = np.meshgrid(np.arange(0, 360, 15.0), [-20.0, 0.0, 20.0, 45.0])
    a, e = np.radians(az.ravel()), np.radians(el.ravel())
    r = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)
    return r, np.stack([az.ravel(), el.ravel()], 1)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def basis(r):
    """Tangent basis at r; at the poles, the y axis and r x y."""
    if np.hypot(r[0], r[1]) < 1e-9:
        u1 = np.array([0.0, 1.0, 0.0])
        return u1, np.cross(r, u1)
    u1 = np.cross([0.0, 0.0, 1.0], r)
    u1 /= np.linalg.norm(u1)
    return u1, np.cross(r, u1)


def exp_map(r, v):
    """Unit vectors at tangent displacements v (n, 3) from r, in radians."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.cos(n) * r + np.where(n > 0, np.sin(n) * v / np.maximum(n, 1e-15), 0.0)


def log_map(r, u1, u2, p):
    """Tangent coordinates (deg) at r of unit vectors p (n, 3)."""
    c = np.clip(p @ r, -1.0, 1.0)
    v = p - c[:, None] * r
    n = np.linalg.norm(v, axis=1)
    t = np.where(n[:, None] > 1e-12, v * (np.arccos(c) / np.maximum(n, 1e-12))[:, None], 0.0)
    return np.degrees(np.stack([t @ u1, t @ u2], 1))


def local_mask(p, t, limit=LOCAL):
    """Responses p (n, 3) within limit (deg) of target t that are not quadrant errors (polar error above 90 deg);
    the polar criterion is not applied within 90 - POLAR_LAT deg of the interaural axis."""
    near = np.degrees(np.arccos(np.clip(p @ t, -1, 1))) < limit
    if abs(np.degrees(np.arcsin(np.clip(t[1], -1, 1)))) >= POLAR_LAT:
        return near
    dpol = np.degrees(np.arctan2(p[:, 2], p[:, 0]) - np.arctan2(t[2], t[0]))
    return near & (np.abs((dpol + 180) % 360 - 180) <= 90)


def vmf_perturb(p, kappa, rng):
    """Unit vectors p (n, 3), each displaced by an independent von Mises-Fisher sample of concentration kappa."""
    n = len(p)
    u = rng.random(n)
    w = 1 + np.log(u + (1 - u) * np.exp(-2 * kappa)) / kappa
    psi = 2 * np.pi * rng.random(n)
    a = np.where(np.abs(p[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    e1 = np.cross(a, p)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(p, e1)
    sw = np.sqrt(np.clip(1 - w ** 2, 0, None))
    return w[:, None] * p + sw[:, None] * (np.cos(psi)[:, None] * e1 + np.sin(psi)[:, None] * e2)


def cue_list(ar):
    g = ar.spectral_gradient
    return [ar.itd, ar.ild, g[:, :, 0], g[:, :, 1]]


def fit_cues(coords, cues, order=N_SH, reg=REG):
    """SH coefficients of each cue array as in the model's SHMAX interpolation (bayesian_listener.resample): the
    unmeasured cap filled by a low-order fit, then a Tikhonov fit with the Bau damping."""
    comp, mask = rs.complement_sampling(coords)
    if np.any(mask):
        with contextlib.redirect_stdout(io.StringIO()):
            n_low = rs.find_max_order(coords, N_max=5, condition_threshold=12.25)
        Y = sy.spherical.spherical_harmonic_basis_real(n_low, coords)
        low = [np.linalg.pinv(Y) @ c for c in cues]
        Yc = sy.spherical.spherical_harmonic_basis_real(n_low, comp[mask])
        cues = [np.concatenate((c, Yc @ lo), -2) for c, lo in zip(cues, low)]
    xyz = comp.cartesian / np.linalg.norm(comp.cartesian, axis=1, keepdims=True)
    Y = sh_real(order, xyz)
    Yinv = np.linalg.solve(Y.T @ Y + reg * rs.build_bau_damping(order), Y.T)
    return [Yinv @ c for c in cues]


class CueField:
    """The observer's cue field, evaluable at any direction: cue vectors (ITD, ILD, spectral gradients of both ears)."""

    def __init__(self, ar, order=N_SH, coef=None):
        self.order = order
        self.coef = fit_cues(ar.coords, cue_list(ar), order) if coef is None else coef

    def __call__(self, xyz):
        Y = sh_real(self.order, xyz)
        return np.hstack([Y @ c for c in self.coef])


def fisher(field, r, w):
    """Fisher matrix (rad^-2) of the cue field at r, cues scaled by w = 1 / noise sd; also the tangent basis."""
    u1, u2 = basis(r)
    d = np.radians(FD)
    f = field(exp_map(r, np.array([u1 * d, -u1 * d, u2 * d, -u2 * d]))) * w
    J = np.stack([(f[0] - f[1]) / (2 * d), (f[2] - f[3]) / (2 * d)], -1)
    return J.T @ J, u1, u2


def listener_params(sid, noise_scale=1.0):
    """Model parameters of the listener with SONICOM id sid (results/listener_fits.csv), with all three noise
    constants scaled by noise_scale, and the listener's motor scatter (deg)."""
    r = listeners.fits().loc[sid]
    params = dict(sigma_itd=SIGMA_ITD * noise_scale, sigma_ild=SIGMA_ILD * noise_scale,
                  sigma_spectral=float(r.sigma_spectral) * noise_scale, sigma_prior=float(r.sigma_prior))
    return params, float(r.sigma_motor)


def make_listener(sid, params, sigma_motor):
    """Listener with its target cues computed from the measured HRTFs."""
    bl = Listener(str(paths.sofa(sid)), kappa_motor=sigma_to_kappa(sigma_motor), **params)
    with contextlib.redirect_stdout(io.StringIO()):
        bl.compute_target(use_cache=False)
    return bl


def whitening(bl):
    """Noise covariance Sigma of the cues, a whitening matrix Us (Us^T Sigma Us = I) and the Cholesky factor of
    Sigma."""
    sigma = bl.target.sigma_matrix(bl.parameters)
    vals, vecs = np.linalg.eigh(sigma)
    return sigma, vecs * np.sqrt(1.0 / vals)[:, None], np.linalg.cholesky(sigma)


def patch_templates(r, u1, u2, sd, V, half):
    """Dense templates around r in the coordinates of its J^-1 ellipse: axes V, threshold sd along each (deg),
    half-widths half (deg), spacing PATCH_H sd."""
    axes = [np.arange(-h, h + 1e-9, PATCH_H * s) for h, s in zip(half, sd)]
    a, b = np.meshgrid(*axes, indexing="ij")
    tan = np.radians(np.stack([a.ravel(), b.ravel()], 1) @ V.T)
    return exp_map(r, tan[:, :1] * u1 + tan[:, 1:] * u2)
