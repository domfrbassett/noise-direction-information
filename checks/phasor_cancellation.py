"""Magnitude of the SH-fitted unit phasor of the DTF residual midway between measured rings, per 1-ERB band.

Where the residual phase turns between rings by more than the measurements determine, the fitted phasor shrinks.
Prints the fraction of (direction, ear) pairs with |phasor| < 0.5 by frequency region, median over 12 heads.
Usage: python -m checks.phasor_cancellation
"""
import json

import numpy as np

from dirinfo import field, parallel
from dirinfo import hrtf as hr
from dirinfo.shfield import FLOOR_DB, ShField, delays, fit, sh_real
from stages.field_cv import erb_matrix

P = json.loads(field.PARAMS.read_text())
MID_EL = np.array([-37.5, -25, -15, -5, 5, 15, 25, 37.5, 52.5, 67.5])
AZ = np.arange(0, 360, 5.0)


def head(sid):
    r, f, H, _ = hr.dtf_spectra(sid)
    floor = 10 ** (FLOOR_DB / 20) * np.abs(H).max()
    res = H * np.exp(2j * np.pi * f * delays(f, H)[..., None])
    u = res / np.maximum(np.abs(res), floor)
    cap = ShField.CAP[ShField.CAP[:, 2] < r[:, 2].min() - np.sin(np.radians(2.5))]
    n = P["order_ph"]
    c = fit(r, u.real, n, P["lam_ph"], cap) + 1j * fit(r, u.imag, n, P["lam_ph"], cap)
    a, e = np.meshgrid(np.radians(AZ), np.radians(MID_EL))
    q = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    m = np.abs(np.einsum("nk,kef->nef", sh_real(n, q), c))
    B = erb_matrix(f)
    return sid, (B @ (m < 0.5).mean((0, 1))) / B.sum(1)


def main():
    _, f, _, _ = hr.dtf_spectra(hr.HEADS_12[0])
    B = erb_matrix(f)
    fc = (B @ f) / B.sum(1)
    out = sorted(parallel.imap(head, hr.HEADS_12, 2, ordered=False), key=lambda x: x[0])
    frac = np.median([o[1] for o in out], 0)
    for lo, hi in ((100, 1500), (1500, 3000), (3000, 5000), (5000, 8000), (8000, 12000), (12000, 16000)):
        k = (fc >= lo) & (fc < hi)
        print(f"{lo:5d}-{hi:5d} Hz  fraction |u| < 0.5: {frac[k].mean():.4f}")


if __name__ == "__main__":
    main()
