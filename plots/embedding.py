"""Approximately isometric embedding in R^3 of the direction sphere with the Fisher metric of the cue stage
(log-Euclidean mean over the 34 listeners' heads), elevation -30 to 75 deg: geodesic d' distances on a 3-deg grid
(8-neighbour graph, edge length from the metric at the edge midpoint), classical multidimensional scaling to three
dimensions, stress minimisation on the d' distances between grid neighbours up to 4 steps apart, then the first
fundamental form matched to the metric cell by cell. kind: cues (each listener's sigma_mon) or cues125 (1.25 dB).
Usage: python -m plots.embedding [kind]
Output: results/embedding_<kind>.npz
"""
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from dirinfo import matrices, paths
from plots import sphere_draw as sd

STEP = 3


def fields(kind="cues"):
    """Log-Euclidean mean over heads of the cue-stage Fisher matrix (rad^-2), the matrix logarithm interpolated by
    periodic cubic splines onto a 1-deg grid: azimuth (-180 to 179), elevation (-30 to 75), J (az, el, 2, 2)."""
    d = matrices.load()
    Gs = (d["G125"] if kind == "cues125" else d["G"]).sum(2)
    J = np.linalg.inv(sd.logmean(np.linalg.inv(Gs)))
    az0, el0 = np.unique(d["az"]), np.unique(d["el"])
    Jg = np.empty((len(az0), len(el0), 2, 2))
    for k, (a, e) in enumerate(zip(d["az"], d["el"])):
        Jg[np.searchsorted(az0, a), np.searchsorted(el0, e)] = J[k]
    w, V = np.linalg.eigh(Jg)
    L = np.einsum("...ij,...j,...kj->...ik", V, np.log(w), V)
    ext = np.concatenate([L[-3:], L, L[:3]], 0)
    aze = np.r_[az0[-3:] - 360, az0, az0[:3] + 360]
    az, el = np.arange(-180, 180, 1.0), np.arange(el0[0], el0[-1] + 0.1, 1.0)
    Li = np.empty((len(az), len(el), 2, 2))
    for i in range(2):
        for j in range(2):
            Li[..., i, j] = RectBivariateSpline(aze, el0, ext[..., i, j], ky=min(3, len(el0) - 1))(az, el)
    w, V = np.linalg.eigh(Li)
    return az, el, np.einsum("...ij,...j,...kj->...ik", V, np.exp(w), V)


def refine_metric(X, J, az, el, step, bend=1.0, iters=3000):
    """Minimise, over grid cells, the squared relative mismatch between the first fundamental form of the embedding
    (forward differences in tangent coordinates: azimuth times cos(elevation), elevation; radians) and J, plus bend
    times the squared second differences along azimuth and elevation. step: grid spacing (deg)."""
    na, ne = X.shape[:2]
    du = np.radians(step) * np.cos(np.radians(el))[None, :ne - 1, None]
    dv = np.radians(step)
    M = np.linalg.inv(J[:, :ne - 1])

    def fg(x):
        X = x.reshape(na, ne, 3)
        a = np.roll(X, -1, 0)[:, :ne - 1] - X[:, :ne - 1]
        b = X[:, 1:] - X[:, :ne - 1]
        G = np.empty((na, ne - 1, 2, 2))
        G[..., 0, 0] = (a * a).sum(-1) / du[..., 0] ** 2
        G[..., 0, 1] = G[..., 1, 0] = (a * b).sum(-1) / (du[..., 0] * dv)
        G[..., 1, 1] = (b * b).sum(-1) / dv ** 2
        R = G - J[:, :ne - 1]
        MR = M @ R
        loss = np.einsum("abij,abji->", MR, MR)
        D = 2 * MR @ M
        ga = 2 * D[..., 0, 0, None] * a / du ** 2 + 2 * D[..., 0, 1, None] * b / (du * dv)
        gb = 2 * D[..., 1, 1, None] * b / dv ** 2 + 2 * D[..., 0, 1, None] * a / (du * dv)
        g = np.zeros_like(X)
        g[:, :ne - 1] -= ga + gb
        g += np.roll(np.pad(ga, ((0, 0), (0, 1), (0, 0))), 1, 0)
        g[:, 1:] += gb
        La = np.roll(X, -1, 0) - 2 * X + np.roll(X, 1, 0)
        Le = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
        loss += bend * ((La ** 2).sum() + (Le ** 2).sum())
        gL = 2 * bend * (np.roll(La, 1, 0) - 2 * La + np.roll(La, -1, 0))
        gE = np.zeros_like(X)
        gE[:, 2:] += Le
        gE[:, 1:-1] -= 2 * Le
        gE[:, :-2] += Le
        g += gL + 2 * bend * gE
        return loss, g.ravel()

    res = minimize(fg, X.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=iters))
    cells = X[:, :-1].size / 3
    print("metric refinement: loss %.3g -> %.3g per cell" % (fg(X.ravel())[0] / cells, res.fun / cells))
    return res.x.reshape(na, ne, 3)


def main(kind="cues"):
    az1, el1, J1 = fields(kind)                                       # 1-deg grid, rad^-2
    ia, ie = np.arange(0, len(az1), STEP), np.arange(0, len(el1), STEP)
    az, el = az1[ia], el1[ie]
    J = J1[np.ix_(ia, ie)]
    na, ne = len(az), len(el)
    idx = np.arange(na * ne).reshape(na, ne)
    rows, cols, w = [], [], []
    for da, de in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for i in range(na):
            for j in range(ne):
                jj = j + de
                if not 0 <= jj < ne:
                    continue
                ii = (i + da) % na
                em = np.radians(0.5 * (el[j] + el[jj]))
                dx = np.radians(np.array([STEP * da * np.cos(em), STEP * de]))
                M = 0.5 * (J[i, j] + J[ii, jj])
                rows.append(idx[i, j]), cols.append(idx[ii, jj]), w.append(np.sqrt(dx @ M @ dx))
    n = na * ne
    G = coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
    D = shortest_path(G, directed=False)
    C = np.eye(n) - 1 / n
    lam, V = np.linalg.eigh(-0.5 * C @ (D ** 2) @ C)
    X = V[:, -3:][:, ::-1] * np.sqrt(lam[-3:][::-1])
    share = lam[-3:].sum() / lam[lam > 0].sum()
    # local stress refinement: neighbours within 4 grid steps, target = geodesic d'
    I, K = [], []
    for i in range(na):
        for j in range(ne):
            for da in range(-4, 5):
                for de in range(-4, 5):
                    if (da, de) <= (0, 0) or not 0 <= j + de < ne:
                        continue
                    I.append(idx[i, j]), K.append(idx[(i + da) % na, j + de])
    I, K = np.array(I), np.array(K)
    T = D[I, K]

    def ratios(X):
        return np.linalg.norm(X[I] - X[K], axis=1) / T

    r0 = ratios(X)
    lr = 0.05
    for it in range(3000):
        d = X[I] - X[K]
        L = np.linalg.norm(d, axis=1)
        g = ((L - T) / (L * T ** 2))[:, None] * d
        grad = np.zeros_like(X)
        np.add.at(grad, I, g), np.add.at(grad, K, -g)
        X -= lr * grad / np.maximum(1e-9, np.abs(grad).max()) * (0.999 ** it)
    X = refine_metric(X.reshape(na, ne, 3), J, az, el, STEP).reshape(-1, 3)
    r1 = ratios(X)
    # orientation: viewed from the high-elevation side, azimuth must increase anticlockwise (as on the sphere)
    Xg = X.reshape(na, ne, 3)
    up = Xg[:, -1].mean(0) - Xg[:, 0].mean(0)

    def at(a, e):
        return Xg[int(np.argmin(np.abs(az - a))), int(np.argmin(np.abs(el - e)))]

    if np.dot(np.cross(at(90, 0) - at(0, 0), at(-180, 0) - at(0, 0)), up) < 0:
        X[:, 0] *= -1
    np.savez(paths.results(f"embedding_{kind}.npz"), az=az, el=el, X=X.reshape(na, ne, 3), share=share,
             ratio_mds=np.percentile(r0, [5, 50, 95]), ratio=np.percentile(r1, [5, 50, 95]), J=J)
    print("MDS share", share.round(3), "local length ratio 5/50/95%: mds", np.percentile(r0, [5, 50, 95]).round(3),
          "refined", np.percentile(r1, [5, 50, 95]).round(3))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cues")
