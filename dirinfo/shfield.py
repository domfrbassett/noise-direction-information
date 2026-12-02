"""Spherical-harmonic representation of SONICOM DTFs, evaluable at any direction."""
from __future__ import annotations

import numpy as np

from . import hrtf as hr

FLOOR_DB = -120.0
COND_LOW = 12.25


def sh_real(n_max: int, xyz: np.ndarray) -> np.ndarray:
    """Real N3D spherical harmonics, ACN order, no Condon-Shortley phase, at unit vectors xyz (n, 3)."""
    ct, st, phi = xyz[:, 2], np.sqrt(np.maximum(0.0, 1 - xyz[:, 2] ** 2)), np.arctan2(xyz[:, 1], xyz[:, 0])
    Y = np.empty((len(ct), (n_max + 1) ** 2))
    pmm = np.full(len(ct), np.sqrt(1 / (4 * np.pi)))
    for m in range(n_max + 1):
        if m > 0:
            pmm = np.sqrt((2 * m + 1) / (2 * m)) * st * pmm
        cm, sm = np.cos(m * phi), np.sin(m * phi)
        p2, p1 = None, pmm
        for n in range(m, n_max + 1):
            if n == m:
                p = pmm
            elif n == m + 1:
                p = np.sqrt(2 * m + 3) * ct * pmm
            else:
                p = np.sqrt((4 * n * n - 1) / (n * n - m * m)) * (
                    ct * p1 - np.sqrt(((n - 1) ** 2 - m * m) / (4 * (n - 1) ** 2 - 1)) * p2)
            if n > m:
                p2, p1 = p1, p
            if m == 0:
                Y[:, n * n + n] = p
            else:
                Y[:, n * n + n + m] = np.sqrt(2) * p * cm
                Y[:, n * n + n - m] = np.sqrt(2) * p * sm
    return Y


def degrees_of(n_max: int) -> np.ndarray:
    return np.concatenate([np.full(2 * n + 1, n) for n in range(n_max + 1)])


def fibonacci(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = np.pi * (1 + 5 ** 0.5) * k
    s = np.sqrt(1 - z ** 2)
    return np.stack([s * np.cos(phi), s * np.sin(phi), z], 1)


def low_order(r: np.ndarray, n_max: int = 5) -> int:
    """Highest order up to n_max whose basis at r has condition number at most COND_LOW."""
    best = 1
    for n in range(1, n_max + 1):
        if np.linalg.cond(sh_real(n, r)) <= COND_LOW:
            best = n
    return best


def fit(r: np.ndarray, y: np.ndarray, order: int, lam: float, cap: np.ndarray | None = None) -> np.ndarray:
    """SH coefficients ((order+1)^2, ...) of y (D, ...) at unit vectors r, Tikhonov-damped by (1 + n(n+1))^2 on
    degree n.

    The unmeasured cap is filled at the points cap by a low-order least-squares fit before the full fit.
    """
    y2 = y.reshape(len(r), -1)
    if cap is not None and len(cap):
        nl = low_order(r)
        Yl = sh_real(nl, r)
        y2 = np.vstack([y2, sh_real(nl, cap) @ np.linalg.lstsq(Yl, y2, rcond=None)[0]])
        r = np.vstack([r, cap])
    Y = sh_real(order, r)
    d = (1.0 + degrees_of(order) * (degrees_of(order) + 1.0))
    A = Y.T @ Y + lam * np.diag(d ** 2)
    c = np.linalg.solve(A, Y.T @ y2)
    return c.reshape((Y.shape[1],) + y.shape[1:])


def minimum_phase(logmag: np.ndarray, nfft: int) -> np.ndarray:
    """Minimum-phase one-sided spectra from natural-log magnitudes (..., nfft//2+1), by the real cepstrum."""
    full = np.concatenate([logmag, logmag[..., -2:0:-1]], -1)
    c = np.fft.ifft(full, axis=-1).real
    w = np.zeros(nfft)
    w[0], w[nfft // 2] = 1, 1
    w[1:nfft // 2] = 2
    return np.exp(np.fft.fft(c * w, axis=-1)[..., :nfft // 2 + 1])


def delays(f: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Delay (s) of each spectrum from its phase slope between 200 and 1500 Hz."""
    band = (f >= 200) & (f <= 1500)
    ph = np.unwrap(np.angle(H[..., band]), axis=-1)
    om = 2 * np.pi * f[band]
    return -((ph - ph.mean(-1, keepdims=True)) * (om - om.mean())).sum(-1) / ((om - om.mean()) ** 2).sum()


class ShField:
    """DTFs as SH fields: each ear's delay, its log-magnitude per frequency bin, and the residual phase (delay
    removed): up to f_phase the phase of an SH fit to the complex residual, above it the minimum phase of the
    fitted magnitude, offset to be continuous at f_phase."""

    CAP = fibonacci(3000)

    def __init__(self, sid: int, order_mag: int, order_tau: int, order_ph: int, lam_mag: float, lam_tau: float,
                 lam_ph: float, f_phase: float = 3000.0, keep: np.ndarray | None = None):
        r, f, H, _ = hr.dtf_spectra(sid)
        if keep is not None:
            r, H = r[keep], H[keep]
        self.f = f
        self.kc = int(np.searchsorted(f, f_phase))
        floor = 10 ** (FLOOR_DB / 20) * np.abs(H).max()
        logmag = np.log(np.maximum(np.abs(H), floor))
        cap = self.CAP[self.CAP[:, 2] < r[:, 2].min() - np.sin(np.radians(2.5))]
        tau = delays(f, H)
        res = H * np.exp(2j * np.pi * f * tau[..., None])
        self.order_mag, self.order_tau, self.order_ph = order_mag, order_tau, order_ph
        self.c_mag = fit(r, logmag, order_mag, lam_mag, cap)
        self.c_tau = fit(r, tau, order_tau, lam_tau, cap)
        self.c_res = fit(r, res / np.maximum(np.abs(res), floor), order_ph, lam_ph, cap)

    @staticmethod
    def _eval(Y: np.ndarray, c: np.ndarray) -> np.ndarray:
        return (Y @ c.reshape(len(c), -1)).reshape((len(Y),) + c.shape[1:])

    def logmag(self, d: np.ndarray) -> np.ndarray:
        return self._eval(sh_real(self.order_mag, d), self.c_mag)

    def tau(self, d: np.ndarray) -> np.ndarray:
        return sh_real(self.order_tau, d) @ self.c_tau

    def phase(self, d: np.ndarray) -> np.ndarray:
        return np.angle(self._eval(sh_real(self.order_ph, d), self.c_res))

    def residual(self, d: np.ndarray, m: np.ndarray | slice = slice(None)) -> np.ndarray:
        lm = self.logmag(d)
        ph = self.phase(d)
        mp = np.unwrap(np.angle(minimum_phase(lm, hr.NFFT)), axis=-1)
        k = self.kc
        ph[..., k:] = mp[..., k:] - mp[..., k:k + 1] + ph[..., k:k + 1]
        return np.exp(lm[..., m] + 1j * ph[..., m])

    def __call__(self, d: np.ndarray) -> np.ndarray:
        """DTFs (n, 2, F) at unit vectors d (n, 3)."""
        return self.residual(d) * np.exp(-2j * np.pi * self.f * self.tau(d)[..., None])
