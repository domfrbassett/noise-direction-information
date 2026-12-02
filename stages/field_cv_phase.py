"""Cross-validated order and damping of the SH fit to the residual phase, with the full complex DTF error.

Folds as field_cv. Magnitude and delay at the orders and dampings given. Errors at held-out directions, in
1-ERB bands from 100 Hz to 16 kHz: power-weighted mean absolute residual-phase error (rad), and the complex error
10 log10(sum |H - H0|^2 / sum |H0|^2) (dB), median over bands. Barycentric interpolation on the same folds.
Usage: python -m stages.field_cv_phase ORDER_MAG LAM_MAG ORDER_TAU LAM_TAU [--folds {random,ring}] [--orders N ...]
       [--lams L ...] [--heads 12|all]
Output: results/field_cv_phase.npz
"""
from __future__ import annotations

import argparse

import numpy as np

from dirinfo import hrtf as hr
from dirinfo import parallel, paths
from dirinfo.shfield import FLOOR_DB, ShField, degrees_of, delays, fit, low_order, sh_real
from stages.field_cv import bary, erb_matrix, fold_index

ORDERS = (20, 25, 30, 35, 44)
LAMS = (1e-5, 1e-4, 3e-4)


def errors(B, Hp, H0):
    P0 = np.abs(H0) ** 2
    dph = np.abs(np.angle(Hp * np.conj(H0)))
    ph = np.einsum("bf,nef->neb", B, P0 * dph) / np.einsum("bf,nef->neb", B, P0)
    cx = 10 * np.log10(np.einsum("bf,nef->neb", B, np.abs(Hp - H0) ** 2) / np.einsum("bf,nef->neb", B, P0))
    return np.median(ph, -1), np.median(cx, -1)


def head(job):
    sid, folds, orders, lams, cfg = job
    r, f, H, _ = hr.dtf_spectra(sid)
    B = erb_matrix(f)
    floor = 10 ** (FLOOR_DB / 20) * np.abs(H).max()
    logmag = np.log(np.maximum(np.abs(H), floor))
    tau = delays(f, H)
    res = H * np.exp(2j * np.pi * f * tau[..., None])
    u = res / np.maximum(np.abs(res), floor)
    fold = fold_index(r, sid, folds)
    nmax = max(orders)
    e_ph = np.zeros((len(orders), len(lams), len(r), 2))
    e_cx = np.zeros_like(e_ph)
    b_ph, b_cx = np.zeros((len(r), 2)), np.zeros((len(r), 2))
    for k in range(fold.max() + 1):
        tr, te = fold != k, fold == k
        cap = ShField.CAP[ShField.CAP[:, 2] < r[tr, 2].min() - np.sin(np.radians(2.5))]
        Yt = sh_real(nmax, r[te])
        om, tm = cfg["order_mag"], cfg["order_tau"]
        lm = np.einsum("nk,kef->nef", sh_real(om, r[te]), fit(r[tr], logmag[tr], om, cfg["lam_mag"], cap))
        tp = sh_real(tm, r[te]) @ fit(r[tr], tau[tr], tm, cfg["lam_tau"], cap)
        dl = np.exp(-2j * np.pi * f * tp[..., None])
        nl = low_order(r[tr])
        y = u[tr].reshape(tr.sum(), -1)
        y = np.vstack([y, sh_real(nl, cap) @ np.linalg.lstsq(sh_real(nl, r[tr]), y, rcond=None)[0]])
        Ya = sh_real(nmax, np.vstack([r[tr], cap]))
        YtY, Yty = Ya.T @ Ya, Ya.T @ y
        dd = (1.0 + degrees_of(nmax) * (degrees_of(nmax) + 1.0)) ** 2
        for i, n in enumerate(orders):
            m = (n + 1) ** 2
            for j, lam in enumerate(lams):
                c = np.linalg.solve(YtY[:m, :m] + lam * np.diag(dd[:m]), Yty[:m]).reshape((m,) + u.shape[1:])
                ph = np.angle(np.einsum("nk,kef->nef", Yt[:, :m], c))
                e_ph[i, j, te], e_cx[i, j, te] = errors(B, np.exp(lm + 1j * ph) * dl, H[te])
        b_ph[te], b_cx[te] = errors(B, bary(r[tr], f, H[tr])(r[te]), H[te])
    return sid, e_ph, e_cx, b_ph, b_cx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("order_mag", type=int)
    ap.add_argument("lam_mag", type=float)
    ap.add_argument("order_tau", type=int)
    ap.add_argument("lam_tau", type=float)
    ap.add_argument("--folds", choices=("random", "ring"), default="random")
    ap.add_argument("--orders", type=int, nargs="+", default=ORDERS)
    ap.add_argument("--lams", type=float, nargs="+", default=LAMS)
    ap.add_argument("--heads", choices=("12", "all"), default="12")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cfg = dict(order_mag=a.order_mag, lam_mag=a.lam_mag, order_tau=a.order_tau, lam_tau=a.lam_tau)
    subjects = hr.HEADS_12 if a.heads == "12" else hr.SUBJECTS
    jobs = [(s, a.folds, tuple(a.orders), tuple(a.lams), cfg) for s in subjects]
    res = sorted(parallel.imap(head, jobs, a.workers, ordered=False), key=lambda x: x[0])
    np.savez(paths.results("field_cv_phase.npz"), sids=[x[0] for x in res], e_ph=np.stack([x[1] for x in res]),
             e_cx=np.stack([x[2] for x in res]), b_ph=np.stack([x[3] for x in res]), b_cx=np.stack([x[4] for x in res]),
             orders=a.orders, lams=a.lams, folds=a.folds, **cfg)


if __name__ == "__main__":
    main()
