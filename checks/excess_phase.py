"""Stage-1 information with the measured residual phase against a minimum-phase residual over the whole band.

Barycentric field, delta 5 deg, source spectrum known, three directions on the horizontal plane, 12 heads.
Usage: python -m checks.excess_phase
"""
import numpy as np

from dirinfo import hrtf
from dirinfo.interp import HrtfInterpolator, unit
from dirinfo.shfield import minimum_phase
from stages import stage1 as s1


def parts_full(I, d, minphase):
    tri, w = I.weights(d)
    res = I.res[tri]
    mag = np.sqrt(np.einsum("nk,nkef->nef", w, np.abs(res) ** 2))
    if minphase:
        r = minimum_phase(np.log(np.maximum(mag, 1e-12 * mag.max())), hrtf.NFFT)
    else:
        r = mag * np.exp(1j * np.angle(np.einsum("nk,nkef->nef", w, res)))
    return r, np.einsum("nk,nke->ne", w, I.tau[tri])


def run(sid, dirs, d=5.0):
    I = HrtfInterpolator(sid)
    f = I.f
    m = (f >= s1.F_LO) & (f <= s1.F_HI)
    fb, df = f[m], f[1] - f[0]
    weight = np.full(m.sum(), s1.T * df)
    band = s1.band_index(fb)
    S = np.full(m.sum(), 10 ** (s1.LEVEL_DB / 10) / (s1.F_HI - s1.F_LO))
    N = s1.noise_floor(f, I(unit(0.0, 0.0)[None])[0])[:, m]
    out = []
    for mp in (False, True):
        Js = []
        for az, el in dirs:
            az, el = np.array([az]), np.array([el])
            R0, T0 = parts_full(I, unit(az, el), mp)
            R0 = R0[..., m]
            ph = np.exp(-2j * np.pi * fb * T0[..., None])
            dH = []
            da = d / np.cos(np.radians(el))
            for p, q in ((unit(az + da, el), unit(az - da, el)), (unit(az, el + d), unit(az, el - d))):
                (rp, tp), (rq, tq) = parts_full(I, p, mp), parts_full(I, q, mp)
                rp, rq = rp[..., m], rq[..., m]
                st = 2 * np.radians(d)
                dH.append(((rp - rq) / st - 2j * np.pi * fb * R0 * ((tp - tq) / st)[..., None]) * ph)
            J = s1.information((R0 * ph)[0], [dH[0][0], dH[1][0]], S, N, band, weight)[0]
            Js.append(J)
        out.append(np.array(Js))
    return out


def main():
    dirs = [(0, 0), (90, 0), (45, 0)]
    res = [run(s, dirs) for s in hrtf.HEADS_12]
    for k, (a, e) in enumerate(dirs):
        meas = np.array([r[0][k] for r in res])
        mp = np.array([r[1][k] for r in res])
        ra, re = mp[:, 0, 0] / meas[:, 0, 0], mp[:, 1, 1] / meas[:, 1, 1]
        print(f"az {a} el {e}: information ratio minimum phase / measured, "
              f"azimuth median {np.median(ra):.3f} [{ra.min():.3f}, {ra.max():.3f}], "
              f"elevation {np.median(re):.3f} [{re.min():.3f}, {re.max():.3f}]")


if __name__ == "__main__":
    main()
