"""The auditory-nerve stage with the periphery model of Verhulst et al. (2018) (dirinfo.verhulst) in place of the
Zilany et al. (2014) model of matlab/stage2_direction.m; everything else is as there. Same ear filters
(stages/stage2_filters.py), same tokens (matlab/stage2_tokens.m), same channels, fibre counts, window, bands and
estimator; the rates are at the model's 20-kHz output rate, which leaves the frequency bins unchanged. Tokens run in
parallel and each is saved on completion, so an interrupted job resumes where it stopped; one job is one direction
of one head.
Usage: python -m stages.stage2_verhulst SID K [--nder 40] [--ncov 160] [--workers N] [--test]
Output: results/stage2_sh/verhulst_nder<nder>/<sid>_<k>.mat (fields as matlab/stage2_direction.m); finished tokens in
parts/<sid>_<k>/ alongside, removed once the job is complete
"""
import argparse
import os
import shutil
import time
from math import gcd
from multiprocessing import Pool

import numpy as np
from scipy import io
from scipy.signal import upfirdn
from scipy.signal.windows import kaiser

from dirinfo import paths, verhulst

PAIRS = ((1, 2), (3, 4), (5, 6))        # az+ az-, el+ el-, gain+ gain-
NB = 16                                 # frequency bins per band
_job = {}


def resample(x, p, q):
    """x resampled by p/q, as resample(x, p, q) of the Octave signal package (Kaiser-windowed sinc, 60 dB)."""
    g = gcd(p, q)
    p, q = p // g, q // g
    fc = 1 / (2 * max(p, q))
    rejection = 60.0
    L = int(np.ceil((rejection - 8.0) / (28.714 * fc / 10)))
    t = np.arange(-L, L + 1)
    h = kaiser(2 * L + 1, 0.1102 * (rejection - 8.7)) * 2 * p * fc * np.sinc(2 * fc * t)
    Lx, Lh = len(x), len(h)
    Ly = int(np.ceil(Lx * p / q))
    nz_pre = int(np.floor(q - np.mod(L, q)))
    offset = (L + nz_pre) // q
    nz_post = 0
    while np.ceil(((Lx - 1) * p + nz_pre + Lh + nz_post) / q) - offset < Ly:
        nz_post += 1
    hpad = np.r_[np.zeros(nz_pre), h, np.zeros(nz_post)]
    return upfirdn(hpad, x, p, q)[offset:offset + Ly]


def _init(filters, k, tokens, model_dir, parts):
    S = io.loadmat(filters)
    _job.update(parts=parts, ir=S["ir"][k - 1].astype(float), cf=S["cf"].ravel(), nfib=S["nfib"],
                fs=float(S["fs"].squeeze()), tokens=io.loadmat(tokens)["tokens"])
    verhulst.load(model_dir)


def bands():
    """Window (samples at the model output rate), frequency bins and band lower edges, as stage2_direction.m."""
    fsm = verhulst.FS_AN
    win = slice(round(0.06 * fsm), round(0.30 * fsm))
    nw = win.stop - win.start
    df = fsm / nw
    b0 = int(np.ceil(16 / df))
    nband = int(np.floor((6000 / df - b0) / NB))
    bins = b0 + np.arange(nband * NB)
    return win, nw, df, bins, (b0 + np.arange(nband) * NB) * df


def token(job):
    """Spectra Z (channels, bins, perturbations), expected counts P (channels, perturbations) and expected counts
    per fibre (perturbation, ear, cf, sr) of one token."""
    t, ncfg = job
    part = _job["parts"] / f"{t:03d}.npz"
    if part.exists():
        d = np.load(part)
        return t, d["Z"], d["P"], d["counts"]
    ir, cf, nfib = _job["ir"], _job["cf"], _job["nfib"]
    x = _job["tokens"][t - 1]
    p, q = int(verhulst.FS), int(_job["fs"])
    win, nw, _, bins, _ = bands()
    tdres = 1 / verhulst.FS_AN
    ncf = len(cf)
    Z = np.zeros((2 * ncf, len(bins), ncfg), complex)
    P = np.zeros((2 * ncf, ncfg))
    counts = np.zeros((ncfg, 2, ncf, 3))
    for c in range(ncfg):
        R = np.zeros((2 * ncf, nw))
        for e in range(2):
            y = np.convolve(x, ir[c, e])[:len(x)]
            r, _ = verhulst.an_rates(resample(y, p, q), cf)
            rw = r[:, :, win]                                             # (sr, cf, window)
            counts[c, e] = (rw.sum(-1) * tdres).T
            R[e * ncf:(e + 1) * ncf] = np.einsum("is,sit->it", nfib, rw)
        P[:, c] = R.sum(1) * tdres
        F = np.fft.fft(R - R.mean(1, keepdims=True), axis=1) * tdres
        Z[:, :, c] = F[:, bins]
    tmp = part.with_suffix(".tmp.npz")
    np.savez(tmp, Z=Z, P=P, counts=counts)
    tmp.replace(part)
    return t, Z, P, counts


class Sums:
    """Sums over tokens for the Fisher estimate (matlab/stage2_init.m and stage2_accumulate.m)."""

    def __init__(self, p, nbins, step):
        nband = nbins // NB
        self.step = np.asarray(step)
        self.nc, self.nd = [0, 0], [0, 0]
        self.Cs = [np.zeros((p, p, nband), complex) for _ in range(2)]
        self.Zs = [np.zeros((p, nbins), complex) for _ in range(2)]
        self.Ps = [np.zeros(p) for _ in range(2)]
        self.G = [np.zeros((p, p, nband, 3), complex) for _ in range(2)]
        self.dZs = [np.zeros((p, nbins, 3), complex) for _ in range(2)]
        self.Z0s = [np.zeros((p, nbins), complex) for _ in range(2)]
        self.dP = [np.zeros((p, 3)) for _ in range(2)]

    def add(self, Z, P, role):
        """role 0 or 1: covariance token of that half; 2 or 3: derivative token of half 0 or 1."""
        nband = self.Cs[0].shape[2]
        Z0 = Z[:, :, 0]
        if role < 2:
            h = role
            for b in range(nband):
                k = slice(b * NB, (b + 1) * NB)
                self.Cs[h][:, :, b] += Z0[:, k] @ Z0[:, k].conj().T
            self.Zs[h] += Z0
            self.Ps[h] += P[:, 0]
            self.nc[h] += 1
            return
        h = role - 2
        for a, (i, j) in enumerate(PAIRS):
            dZ = (Z[:, :, i] - Z[:, :, j]) / self.step[a]
            for b in range(nband):
                k = slice(b * NB, (b + 1) * NB)
                X = dZ[:, k] @ Z0[:, k].conj().T
                self.G[h][:, :, b, a] += X + X.conj().T
            self.dZs[h][:, :, a] += dZ
            self.dP[h][:, a] += (P[:, i] - P[:, j]) / self.step[a]
        self.Z0s[h] += Z0
        self.nd[h] += 1

    def fisher(self, sel, halves):
        """Jx, J1, J2 (bands, 3, 3) of channels sel with the covariance from the covariance halves given
        (matlab/stage2_fisher.m)."""
        nband = self.Cs[0].shape[2]
        nc = sum(self.nc[h] for h in halves)
        S = sum(self.Cs[h][np.ix_(sel, sel)] for h in halves)
        mu = sum(self.Zs[h][sel] for h in halves) / nc
        Ps = sum(self.Ps[h][sel] for h in halves)
        Jx, J1, J2 = (np.zeros((nband, 3, 3)) for _ in range(3))
        for b in range(nband):
            k = slice(b * NB, (b + 1) * NB)
            C = (S[:, :, b] - nc * (mu[:, k] @ mu[:, k].conj().T)) / ((nc - 1) * NB) + np.diag(Ps / nc)
            M = [[None] * 3 for _ in range(2)]
            for h in range(2):
                n = self.nd[h]
                m0 = self.Z0s[h][sel, k] / n
                for a in range(3):
                    X = (self.dZs[h][sel, k, a] / n) @ m0.conj().T
                    D = (self.G[h][np.ix_(sel, sel)][:, :, b, a] - n * (X + X.conj().T)) / ((n - 1) * NB) \
                        + np.diag(self.dP[h][sel, a] / n)
                    M[h][a] = np.linalg.solve(C, D)
            for i in range(3):
                for j in range(3):
                    Jx[b, i, j] = NB * np.real(np.trace(M[0][i] @ M[1][j]) + np.trace(M[0][j] @ M[1][i])) / 2
                    J1[b, i, j] = NB * np.real(np.trace(M[0][i] @ M[0][j]))
                    J2[b, i, j] = NB * np.real(np.trace(M[1][i] @ M[1][j]))
        return Jx, J1, J2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sid", type=int)
    ap.add_argument("k", type=int, help="direction index of the ear filters (1 front, 7 90 deg azimuth)")
    ap.add_argument("--nder", type=int, default=40)
    ap.add_argument("--ncov", type=int, default=160)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--model-dir")
    ap.add_argument("--test", action="store_true", help="4 derivative and 8 covariance tokens")
    a = ap.parse_args()
    nder, ncov = (4, 8) if a.test else (a.nder, a.ncov)
    ntok = nder + ncov
    filters = paths.results("stage2_sh", "filters", f"{a.sid:04d}.mat")
    tokens = paths.results("stage2_sh", "tokens.mat")
    out_dir = paths.results("stage2_sh", f"verhulst_nder{nder}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (f"{a.sid:04d}_{a.k:02d}" + ("_test" if a.test else "") + ".mat")
    if out.exists():
        print(out, "exists")
        return
    parts = out_dir / "parts" / out.stem
    parts.mkdir(parents=True, exist_ok=True)
    S = io.loadmat(filters)
    cf, nfib = S["cf"].ravel(), S["nfib"]
    ncf, ncfg = len(cf), S["ir"].shape[1]
    _, nw, df, bins, freq_lo = bands()
    g = S["cfg_gain_db"].ravel()
    s = 2 * np.radians(float(S["delta"].squeeze()))
    sums = Sums(2 * ncf, len(bins), [s, s, (g[5] - g[6]) * np.log(10) / 10])
    counts = np.zeros((ntok, 2, ncf, 3))
    dcounts = np.zeros((nder, ncfg - 1, 2, ncf, 3))
    jobs = [(t, ncfg if t <= nder else 1) for t in range(1, ntok + 1)]
    t0 = time.time()
    with Pool(a.workers, _init, (filters, a.k, tokens, a.model_dir, parts)) as pool:
        for t, Z, P, cnt in pool.imap(token, jobs):
            counts[t - 1] = cnt[0]
            if t <= nder:
                dcounts[t - 1] = cnt[1:]
                role = 2 + (t > nder / 2)
            else:
                role = int(t > nder + ncov / 2)
            sums.add(Z, P, role)
            print(f"token {t}/{ntok}  {time.time() - t0:.0f} s", flush=True)
    res = {}
    sets = {"both": np.arange(2 * ncf), "left": np.arange(ncf), "right": np.arange(ncf, 2 * ncf)}
    for ear, sel in sets.items():
        for name, halves in (("all", (0, 1)), ("h1", (0,)), ("h2", (1,))):
            Jx, J1, J2 = sums.fisher(sel, halves)
            res[f"Jx_{ear}_{name}"], res[f"J1_{ear}_{name}"], res[f"J2_{ear}_{name}"] = Jx, J1, J2
    res.update(counts=counts, dcounts=dcounts, cf=cf, nfib=nfib, az=S["az"].ravel()[a.k - 1],
               el=S["el"].ravel()[a.k - 1], delta=S["delta"], cfg_gain_db=S["cfg_gain_db"], freq_lo=freq_lo, nb=NB,
               df=df, nc=np.array(sums.nc), nd=np.array(sums.nd), T=nw / verhulst.FS_AN,
               elapsed=time.time() - t0, model="verhulst2018")
    io.savemat(out, res)
    shutil.rmtree(parts)
    if not any(parts.parent.iterdir()):
        parts.parent.rmdir()
    print(out, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
