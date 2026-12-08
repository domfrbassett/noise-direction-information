"""Cross-validated order and damping of the SH DTF fields, against barycentric interpolation on the same folds.

Folds of the measured directions: ten random tenths, or each elevation ring between the lowest and the top one held
out in turn. Errors at held-out directions: level in 1-ERB bands from 100 Hz to 16 kHz (rms over bands, per ear)
and interaural delay.
Usage: python -m stages.field_cv --folds {random,ring} [--orders N ...] [--lams L ...] [--heads 12|all] [--out NAME]
Output: results/<NAME> (default field_cv_<folds>.npz)
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.spatial import ConvexHull

from dirinfo import auditory as aud
from dirinfo import hrtf as hr
from dirinfo import parallel, paths
from dirinfo.interp import HrtfInterpolator
from dirinfo.shfield import FLOOR_DB, ShField, delays, fit, sh_real

ORDERS = (4, 6, 8, 10, 12, 15, 20, 25, 30, 35)
LAMS = (1e-7, 1e-6, 1e-5, 1e-4)
NFOLD = 10


def fold_index(r, sid, folds="random"):
    """Fold of each measured direction: random (NFOLD folds) or by elevation ring (rings below the top one and
    above the lowest one held out in turn; the others always in training)."""
    if folds == "random":
        return np.random.default_rng(sid).permutation(len(r)) % NFOLD
    el = np.round(np.degrees(np.arcsin(np.clip(r[:, 2], -1, 1))))
    rings = np.unique(el)
    f = np.full(len(r), -1)
    for i, e in enumerate(rings[1:-2]):
        f[el == e] = i
    return f


def erb_matrix(f):
    lo, hi = aud.freqtoerb(np.array([100.0, 16000.0]))
    fc = aud.erbtofreq(np.arange(lo, hi))
    bw = aud.audfiltbw(fc)
    return ((f[None] >= fc[:, None] - bw[:, None] / 2) & (f[None] < fc[:, None] + bw[:, None] / 2)).astype(float)


def bary(r, f, H):
    I = HrtfInterpolator.__new__(HrtfInterpolator)
    tau = delays(f, H)
    res = H * np.exp(2j * np.pi * f * tau[..., None])
    ring = np.isclose(r[:, 2], r[:, 2].min())
    I.f = f
    I.r = np.vstack([r, [[0.0, 0.0, -1.0]]])
    I.res = np.concatenate([res, res[ring].mean(0, keepdims=True)])
    I.tau = np.concatenate([tau, tau[ring].mean(0, keepdims=True)])
    hull = ConvexHull(I.r)
    I.tri, I.eq = hull.simplices, hull.equations
    return I


def head(job):
    sid, folds, orders, lams = job
    r, f, H, _ = hr.dtf_spectra(sid)
    B = erb_matrix(f)
    lev = lambda P: 10 * np.log10(np.einsum("bf,nef->neb", B, P) + 1e-30)
    floor = 10 ** (FLOOR_DB / 20) * np.abs(H).max()
    logmag = np.log(np.maximum(np.abs(H), floor))
    tau = delays(f, H)
    fold = fold_index(r, sid, folds)
    nmax = max(orders)
    e_mag = np.zeros((len(orders), len(lams), len(r), 2))
    e_itd = np.zeros((len(orders), len(lams), len(r)))
    b_mag, b_itd = np.zeros((len(r), 2)), np.zeros(len(r))
    L0 = lev(np.abs(H) ** 2)
    for k in range(fold.max() + 1):
        tr, te = fold != k, fold == k
        cap = ShField.CAP[ShField.CAP[:, 2] < r[tr, 2].min() - np.sin(np.radians(2.5))]
        Yt = sh_real(nmax, r[te])
        for i, n in enumerate(orders):
            m = (n + 1) ** 2
            for j, lam in enumerate(lams):
                cm = fit(r[tr], logmag[tr], n, lam, cap)
                ct = fit(r[tr], tau[tr], n, lam, cap)
                lm = np.einsum("nk,kef->nef", Yt[:, :m], cm)
                e_mag[i, j, te] = np.sqrt(np.mean((lev(np.exp(2 * lm)) - L0[te]) ** 2, -1))
                tp = Yt[:, :m] @ ct
                e_itd[i, j, te] = np.abs((tp[:, 0] - tp[:, 1]) - (tau[te, 0] - tau[te, 1]))
        I = bary(r[tr], f, H[tr])
        Hb = I(r[te])
        b_mag[te] = np.sqrt(np.mean((lev(np.abs(Hb) ** 2) - L0[te]) ** 2, -1))
        b_itd[te] = np.abs((delays(f, Hb)[:, 0] - delays(f, Hb)[:, 1]) - (tau[te, 0] - tau[te, 1]))
    return sid, e_mag, e_itd, b_mag, b_itd, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", choices=("random", "ring"), default="ring")
    ap.add_argument("--orders", type=int, nargs="+", default=ORDERS)
    ap.add_argument("--lams", type=float, nargs="+", default=LAMS)
    ap.add_argument("--heads", choices=("12", "all"), default="12")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    subjects = hr.HEADS_12 if a.heads == "12" else hr.subjects()
    jobs = [(s, a.folds, tuple(a.orders), tuple(a.lams)) for s in subjects]
    res = sorted(parallel.imap(head, jobs, a.workers, ordered=False), key=lambda x: x[0])
    out = paths.results(a.out or f"field_cv_{a.folds}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, sids=[x[0] for x in res], e_mag=np.stack([x[1] for x in res]), e_itd=np.stack([x[2] for x in res]),
             b_mag=np.stack([x[3] for x in res]), b_itd=np.stack([x[4] for x in res]), r=res[0][5],
             orders=a.orders, lams=a.lams, folds=a.folds)


if __name__ == "__main__":
    main()
