"""Interpolation of SONICOM DTFs between measured directions."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from . import hrtf as hr


class HrtfInterpolator:
    """Barycentric interpolation of DTFs on the convex hull of the measured directions.

    Each ear's spectrum is split into a delay, from the phase slope between 200 and 1500 Hz, and
    a residual; the delay is interpolated linearly, the residual in energy with the phase of its
    linear interpolation, and the two are recombined. A virtual vertex at the south pole carries
    the mean of the lowest measured ring, so arrivals from below it are blended towards that ring.
    """

    def __init__(self, sid: int):
        r, f, H, w = hr.dtf_spectra(sid)
        self.r, self.f, self.w = r, f, w
        band = (f >= 200) & (f <= 1500)
        ph = np.unwrap(np.angle(H[..., band]), axis=-1)
        om = 2 * np.pi * f[band]
        slope = ((ph - ph.mean(-1, keepdims=True)) * (om - om.mean())).sum(-1) / ((om - om.mean()) ** 2).sum()
        self.tau = -slope                                           # (D, 2) seconds
        self.res = H * np.exp(2j * np.pi * f * self.tau[..., None])  # delay removed
        self.H = H
        ring = np.isclose(r[:, 2], r[:, 2].min())
        self.r = np.vstack([r, [[0.0, 0.0, -1.0]]])
        self.res = np.concatenate([self.res, self.res[ring].mean(0, keepdims=True)])
        self.tau = np.concatenate([self.tau, self.tau[ring].mean(0, keepdims=True)])
        hull = ConvexHull(self.r)
        self.tri = hull.simplices
        self.eq = hull.equations

    def _bary(self, tri: np.ndarray, d: np.ndarray, t: np.ndarray, score: np.ndarray):
        P = d / score[np.arange(len(d)), t][:, None]
        A, B, Cc = self.r[tri[:, 0]], self.r[tri[:, 1]], self.r[tri[:, 2]]
        v0, v1, v2 = B - A, Cc - A, P - A
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 ** 2
        b1 = (d11 * d20 - d01 * d21) / den
        b2 = (d00 * d21 - d01 * d20) / den
        return np.stack([1 - b1 - b2, b1, b2], 1)

    def weights(self, d: np.ndarray):
        """Triangle vertex indices (n, 3) and barycentric weights (n, 3) for unit vectors d (n, 3).

        Among facets hit by the ray (ties on coplanar facets included), the one containing the
        intersection point is chosen.
        """
        n, off = self.eq[:, :3], self.eq[:, 3]
        score = (d @ n.T) / (-off)
        best = score.max(1, keepdims=True)
        cand = np.argsort(-score, axis=1)[:, :12]
        tri = np.empty((len(d), 3), int)
        wts = np.empty((len(d), 3))
        worst = np.full(len(d), -np.inf)
        for c in range(cand.shape[1]):
            t = cand[:, c]
            ok = score[np.arange(len(d)), t] >= best[:, 0] - 1e-9
            b = self._bary(self.tri[t], d, t, score)
            mn = b.min(1)
            upd = ok & (mn > worst)
            tri[upd], wts[upd], worst[upd] = self.tri[t][upd], b[upd], mn[upd]
        wts = np.clip(wts, 0, None)
        return tri, wts / wts.sum(1, keepdims=True)

    def __call__(self, d: np.ndarray) -> np.ndarray:
        """Interpolated DTFs (n, 2, F) at unit vectors d (n, 3)."""
        tri, wts = self.weights(d)
        mag = np.sqrt(np.einsum("nk,nkef->nef", wts, np.abs(self.res[tri]) ** 2))
        res = mag * np.exp(1j * np.angle(np.einsum("nk,nkef->nef", wts, self.res[tri])))
        tau = np.einsum("nk,nke->ne", wts, self.tau[tri])
        return res * np.exp(-2j * np.pi * self.f * tau[..., None])


def parts(I: HrtfInterpolator, d: np.ndarray, m: np.ndarray | slice = slice(None)):
    """Interpolated residuals (n, 2, F') on frequencies m and delays (n, 2) at unit vectors d (n, 3)."""
    if hasattr(I, "residual"):
        return I.residual(d, m), I.tau(d)
    tri, w = I.weights(d)
    res = I.res[tri][..., m]
    mag = np.sqrt(np.einsum("nk,nkef->nef", w, np.abs(res) ** 2))
    return mag * np.exp(1j * np.angle(np.einsum("nk,nkef->nef", w, res))), np.einsum("nk,nke->ne", w, I.tau[tri])


def unit(az, el):
    """Unit vectors (..., 3) from azimuth and elevation in degrees; +y is left."""
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
