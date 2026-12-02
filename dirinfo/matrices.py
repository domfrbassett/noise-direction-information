"""Per-head 2x2 Fisher matrices of the 34 listeners' heads, gathered from the stage results into one cache.

J1: ear signals (delta 1 deg, nominal noise, level and band gains roved with sd 10 dB, both ears).
G: per-cue Fisher matrices of the cue stage (spectral, ILD, ITD), delta 1 deg, each listener's own sigma_mon.
G125: the same with sigma_mon = 1.25 dB.
Jobs, C: Fisher matrix of the localisation observer and covariance of its MAP responses (96 directions), each
listener's own parameters. Matrices in rad^-2, covariances in rad^2.
"""
from __future__ import annotations

import numpy as np

from . import hrtf, listeners, paths

CACHE = paths.results("matrices.npz")
SIG_ILD, SIG_ITD = 1.0, 0.569


def build():
    heads = list(hrtf.LISTENERS_34)
    own = listeners.sigma_mon()
    f1 = [paths.results("stage1_sh", f"{s:04d}.npz") for s in heads]
    f3 = [paths.results("stage3_sh", f"{s:04d}.npz") for s in heads]
    z = np.load(f3[0])
    J1 = np.stack([np.load(f)["J"][:, 1, 1, 3, 0] for f in f1])

    def gram(f, smon):
        return np.load(f)["gram"][:, 1] / (np.array([smon, SIG_ILD, SIG_ITD]) ** 2)[None, :, None, None]

    G = np.stack([gram(f, own[s]) for f, s in zip(f3, heads)])          # head, direction, cue family, 2, 2
    G125 = np.stack([gram(f, 1.25) for f in f3])
    out = dict(heads=heads, az=z["az"], el=z["el"], J1=J1, G=G, G125=G125, smon=[own[s] for s in heads])
    fo = [paths.results("observer", f"P{s:04d}.npz") for s in heads]
    if all(f.exists() for f in fo):
        out.update(listeners=[f.stem for f in fo], oazel=np.load(fo[0])["azel"],
                   Jobs=np.stack([np.load(f)["g"] for f in fo]),
                   C=np.radians(1) ** 2 * np.stack([np.load(f)["C_map"] for f in fo]))
    np.savez(CACHE, **out)


def load():
    if not CACHE.exists():
        build()
    return dict(np.load(CACHE))


if __name__ == "__main__":
    build()
    print({k: v.shape for k, v in load().items()})
