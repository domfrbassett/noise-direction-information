"""Geodesic circles of radius 1 (d') of the cue metric: the exponential map at each centre applied to the unit circle
of the metric there, integrated as geodesics in (azimuth, elevation) coordinates (radians), metric S J S with
S = diag(cos elevation, 1), J on a 1-deg grid (plots.embedding.fields)."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def _closed(F):
    return np.concatenate([F, F[:1]], 0)


class Metric:
    def __init__(self, az, el, J):
        self.az, self.el, self.J = az, el, J
        c = np.cos(np.radians(el))[None, :]
        g = J.copy()
        g[..., 0, 0] *= c ** 2
        g[..., 0, 1] *= c
        g[..., 1, 0] *= c
        h = np.radians(1.0)
        # dg[..., i, j, l] = d_l g_ij
        dg = np.stack([(np.roll(g, -1, 0) - np.roll(g, 1, 0)) / (2 * h), np.gradient(g, h, axis=1)], -1)
        # Gamma^k_ij = 1/2 g^kl (d_i g_jl + d_j g_il - d_l g_ij)
        s = dg.transpose(0, 1, 4, 2, 3) + dg.transpose(0, 1, 2, 4, 3) - dg
        G = 0.5 * np.einsum("...kl,...ijl->...kij", np.linalg.inv(g), s)
        aze = np.r_[az, az[0] + 360]
        self.fG = RegularGridInterpolator((aze, el), _closed(G))
        self.fg = RegularGridInterpolator((aze, el), _closed(g))

    def _wrap(self, x):
        p = np.degrees(x).copy()
        p[..., 0] = (p[..., 0] - self.az[0]) % 360 + self.az[0]
        p[..., 1] = np.clip(p[..., 1], self.el[0], self.el[-1])
        return p

    def circle(self, a, e, n=72, steps=60):
        i, j = int(np.argmin(np.abs(self.az - a))), int(np.argmin(np.abs(self.el - e)))
        w, V = np.linalg.eigh(self.J[i, j])
        th = np.linspace(0, 2 * np.pi, n + 1)
        t = V @ (np.stack([np.cos(th), np.sin(th)]) / np.sqrt(w)[:, None])        # tangent, rad
        v = np.stack([t[0] / np.cos(np.radians(self.el[j])), t[1]], 1)             # coordinate velocity
        x = np.tile(np.radians([self.az[i], self.el[j]]), (n + 1, 1))

        def f(x, v):
            G = self.fG(self._wrap(x))
            return v, -np.einsum("nkij,ni,nj->nk", G, v, v)

        dt = 1.0 / steps
        L = np.zeros(n + 1)
        for _ in range(steps):                                                      # fourth-order Runge-Kutta
            k1 = f(x, v)
            k2 = f(x + dt / 2 * k1[0], v + dt / 2 * k1[1])
            k3 = f(x + dt / 2 * k2[0], v + dt / 2 * k2[1])
            k4 = f(x + dt * k3[0], v + dt * k3[1])
            g = self.fg(self._wrap(x))
            L += dt * np.sqrt(np.einsum("ni,nij,nj->n", v, g, v))
            x = x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            v = v + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        return np.degrees(x), L                                                    # (n+1, 2) az, el deg; arc length
