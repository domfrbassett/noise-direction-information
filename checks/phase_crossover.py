"""Ring-holdout complex DTF error per 1-ERB band: SH-fitted residual phase against the minimum phase of the fitted
magnitude. Sets the frequency above which the field uses minimum phase.
Usage: python -m checks.phase_crossover
"""
import json

import numpy as np

from dirinfo import auditory as aud
from dirinfo import field, parallel
from dirinfo import hrtf as hr
from dirinfo.shfield import FLOOR_DB, ShField, delays, fit, minimum_phase, sh_real
from stages.field_cv import erb_matrix, fold_index

P = json.loads(field.PARAMS.read_text())


def head(sid):
    r, f, H, _ = hr.dtf_spectra(sid)
    B = erb_matrix(f)
    floor = 10 ** (FLOOR_DB / 20) * np.abs(H).max()
    logmag = np.log(np.maximum(np.abs(H), floor))
    tau = delays(f, H)
    res = H * np.exp(2j * np.pi * f * tau[..., None])
    u = res / np.maximum(np.abs(res), floor)
    fold = fold_index(r, sid, "ring")
    E = {"fit": np.full((len(r), 2, B.shape[0]), np.nan), "minph": np.full((len(r), 2, B.shape[0]), np.nan)}
    n = P["order_mag"]
    for k in range(fold.max() + 1):
        tr, te = fold != k, fold == k
        cap = ShField.CAP[ShField.CAP[:, 2] < r[tr, 2].min() - np.sin(np.radians(2.5))]
        Yt = sh_real(n, r[te])
        lm = np.einsum("nk,kef->nef", Yt, fit(r[tr], logmag[tr], n, P["lam_mag"], cap))
        tp = Yt @ fit(r[tr], tau[tr], n, P["lam_tau"], cap)
        dl = np.exp(-2j * np.pi * f * tp[..., None])
        ph = np.angle(np.einsum("nk,kef->nef", Yt, fit(r[tr], u[tr], n, P["lam_ph"], cap)))
        P0 = np.einsum("bf,nef->neb", B, np.abs(H[te]) ** 2)
        for key, Hp in (("fit", np.exp(lm + 1j * ph) * dl), ("minph", minimum_phase(lm, hr.NFFT) * dl)):
            E[key][te] = 10 * np.log10(np.einsum("bf,nef->neb", B, np.abs(Hp - H[te]) ** 2) / P0)
    return E


def main():
    res = list(parallel.imap(head, hr.HEADS_12, 2))
    lo, hi = aud.freqtoerb(np.array([100.0, 16000.0]))
    fc = aud.erbtofreq(np.arange(lo, hi))
    med = {k: np.nanmedian(np.concatenate([r[k].reshape(-1, len(fc)) for r in res]), 0) for k in ("fit", "minph")}
    for c, x, y in zip(fc, med["fit"], med["minph"]):
        print(f"{c:7.0f} Hz  fitted phase {x:6.1f} dB   minimum phase {y:6.1f} dB")


if __name__ == "__main__":
    main()
