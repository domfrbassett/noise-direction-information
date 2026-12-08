"""Change of the ITD of the cue stage from locating the envelope cross-correlation peak by parabolic interpolation,
against the integer-lag peak, in JND units of Reijniers et al. (2014), at the directions of stage 3 of the 34
listeners' heads (smooth DTF field).
Usage: python -m checks.itd_interpolation
Output: results/itd_interpolation.json
"""
import json

import numpy as np
from scipy import signal

from dirinfo import field, hrtf, paths
from dirinfo.interp import unit
from stages import stage3

TAU0, ALPHA = 32.5e-6, 0.095


def itd_pair(x):
    """Integer-lag and interpolated ITD (s) of x (n, 2, time), as stages.stage3.maxiacce_itd."""
    env = np.abs(signal.hilbert(signal.lfilter(*stage3.BUTTER, x, axis=-1), axis=-1))
    ns = env.shape[-1]
    cc = np.fft.irfft(np.fft.rfft(env[:, 0], 2 * ns) * np.conj(np.fft.rfft(env[:, 1], 2 * ns)), 2 * ns)
    cc = np.concatenate([cc[:, -(ns - 1):], cc[:, :ns]], axis=1)
    k = np.argmax(np.abs(cc), axis=1)
    return (k - (ns - 1)) / stage3.FS, stage3.maxiacce_itd(x)


def head(sid):
    I = field.make(sid)
    az, el = np.meshgrid(stage3.AZ, stage3.EL, indexing="ij")
    x = np.fft.irfft(I(unit(az.ravel(), el.ravel())), n=hrtf.NFFT, axis=-1)[..., :stage3.NT]
    ti, tp = itd_pair(x)
    return np.abs(tp - ti) / (TAU0 + ALPHA * np.abs(tp))


def main():
    d = np.concatenate([head(s) for s in hrtf.LISTENERS_34])
    out = {"n": int(d.size), "median_jnd": float(np.median(d)), "p95_jnd": float(np.percentile(d, 95)),
           "max_jnd": float(d.max()), "sample_us": 1e6 / stage3.FS}
    paths.results("itd_interpolation.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
