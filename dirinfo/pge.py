"""Positive spectral gradients for the bayesian_listener model.

bayesian_listener (Barumerli et al., 2023, 2026) registers the positive-gradient convention but does not implement it.
This module provides it, a listener class that uses it over 0.7-16 kHz, and the two-stage fit of Barumerli et al.
(2026) with two changes: the von Mises normaliser is evaluated in scaled form, and targets at exactly 30 deg lateral
angle are kept in the motor-noise stage.

Import ``Listener`` and ``fit_listener`` from here rather than from bayesian_listener.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyfar as pf
from bayesian_listener import auditory_representation as _ar
from bayesian_listener import bayesian_listener as _bl
from bayesian_listener import fitting as _fit
from bayesian_listener import resample
from bayesian_listener.fitting import kappa_to_sigma, sigma_to_kappa
from scipy.special import i0e

__all__ = ["BAND", "Listener", "PositiveGradients", "fit_listener", "kappa_to_sigma", "sigma_to_kappa"]

CONVENTION = "barumerli2023pge"
BAND = (700.0, 16000.0)


@dataclass
class PositiveGradients(_ar._AuditoryRepresentation):
    """ITD, ILD and the positive differences between adjacent gammatone band levels of each ear.

    Built either from band levels (``spectral_cues``, n bands per ear, giving n - 1 gradients) or from gradients
    that have already been interpolated over direction (``spectral_gradient``), which are used as they are.
    """

    convention: str = CONVENTION
    coords: pf.Coordinates = None
    itd: np.ndarray = None
    ild: np.ndarray = None
    spectral_cues: np.ndarray = None
    spectral_gradient: np.ndarray = None
    freqs: np.ndarray = None

    halfwave_rectifier = True

    def __post_init__(self):
        if self.spectral_cues is not None:
            self._band_freqs = np.asarray(self.freqs).copy()
            self.spectral_gradient = np.maximum(np.diff(self.spectral_cues, axis=1), 0.0)
            self.freqs = np.sqrt(self._band_freqs[:-1] * self._band_freqs[1:])
        elif self.spectral_gradient is not None:
            # Interpolated gradients can dip slightly below zero; they are not rectified again.
            self.freqs = np.asarray(self.freqs).copy()
        else:
            raise ValueError("Either spectral_cues or spectral_gradient must be given.")
        self.features = np.hstack([self.itd, self.ild,
                                   self.spectral_gradient[:, :, 0], self.spectral_gradient[:, :, 1]])

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            idx = [idx]
        if self.spectral_cues is not None:
            return PositiveGradients(coords=self.coords[idx], itd=self.itd[idx], ild=self.ild[idx],
                                     spectral_cues=self.spectral_cues[idx], freqs=self._band_freqs)
        return PositiveGradients(coords=self.coords[idx], itd=self.itd[idx], ild=self.ild[idx],
                                 spectral_gradient=self.spectral_gradient[idx], freqs=self.freqs)

    def sigma_matrix(self, parameters: dict) -> np.ndarray:
        return np.diag(np.hstack([parameters["sigma_itd"] ** 2, parameters["sigma_ild"] ** 2,
                                  np.repeat(parameters["sigma_spectral"] ** 2, self.freqs.shape[0] * 2)]))


class Listener(_bl.BayesianListener):
    """BayesianListener with positive spectral gradients over ``BAND`` by default.

    Templates are interpolated in the gradients themselves (Barumerli et al., 2026, Sec. 2.5), not in the band
    levels they come from.
    """

    def compute_target(self, convention=CONVENTION, spectral_range=BAND, **kwargs):
        super().compute_target(convention=convention, spectral_range=list(spectral_range), **kwargs)

    def _interpolate(self, ar, interpolation="SHMAX", interpolation_grid=None):
        if not isinstance(ar, PositiveGradients):
            return super()._interpolate(ar, interpolation, interpolation_grid)
        g = ar.spectral_gradient
        cues, coords = resample.resample([ar.itd, ar.ild, g[:, :, 0], g[:, :, 1]], ar.coords, interpolation_grid,
                                         method=interpolation)
        return PositiveGradients(coords=coords, itd=cues[0], ild=cues[1],
                                 spectral_gradient=np.stack([cues[2], cues[3]], axis=-1), freqs=ar.freqs)


def von_mises_loglik_mc(kappa, resp_lat, est_lat_mc):
    """Negative log-likelihood of the lateral angles, as in bayesian_listener, with log I0 from the scaled Bessel
    function: i0(kappa) overflows near kappa = 710, inside the search range."""
    log_c = -np.log(2 * np.pi) - (np.log(i0e(kappa)) + np.abs(kappa))
    log_pdf = log_c + kappa * np.cos(resp_lat[:, None] - est_lat_mc)
    top = np.max(log_pdf, axis=1, keepdims=True)
    return -np.sum(top[:, 0] + np.log(np.mean(np.exp(log_pdf - top), axis=1)))


def keep_30deg_targets(obs_tbl, tol=1e-9):
    """Copy of the response table in which targets at 30 deg lateral angle sit just inside the limit.

    The motor-noise stage keeps targets with |lateral| <= 30 deg, but a target at exactly 30 deg can compute to a
    rounding error above it. Such targets are moved 2 * tol rad towards the median plane, which changes nothing
    else: targets are matched to the nearest measured direction.
    """
    tbl = obs_tbl.astype({"azi_target": float, "ele_target": float})
    az, el = np.radians(tbl["azi_target"].to_numpy()), np.radians(tbl["ele_target"].to_numpy())
    lim = np.radians(30)
    lat = pf.Coordinates.from_spherical_elevation(az, el, np.ones(len(az))).lateral
    edge = (np.abs(lat) > lim) & (np.abs(lat) <= lim + tol)
    if edge.any():
        x, z = np.cos(el[edge]) * np.cos(az[edge]), np.sin(el[edge])
        y = np.sign(lat[edge]) * np.sin(lim - 2 * tol)
        s = np.sqrt((1 - y ** 2) / (x ** 2 + z ** 2))
        tbl.loc[edge, "azi_target"] = np.degrees(np.arctan2(y, s * x))
        tbl.loc[edge, "ele_target"] = np.degrees(np.arcsin(np.clip(s * z, -1, 1)))
    return tbl


def fit_listener(sofa_path, obs_tbl, targets_coords, **kwargs):
    """Two-stage maximum-likelihood fit of one listener (bayesian_listener.fitting.fit_listener) with this
    module's listener, likelihood and target selection."""
    patched = {"BayesianListener": Listener, "von_mises_loglik_mc": von_mises_loglik_mc}
    saved = {k: getattr(_fit, k) for k in patched}
    try:
        for k, v in patched.items():
            setattr(_fit, k, v)
        return _fit.fit_listener(sofa_path, keep_30deg_targets(obs_tbl), targets_coords, **kwargs)
    finally:
        for k, v in saved.items():
            setattr(_fit, k, v)


_ar.CONVENTIONS[CONVENTION] = PositiveGradients
