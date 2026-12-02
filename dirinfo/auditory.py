"""ERB scale and cochlear place."""
from __future__ import annotations

import numpy as np


def freqtoerb(f):
    return 9.2645 * np.sign(f) * np.log(1 + np.abs(f) * 0.00437)


def erbtofreq(e):
    return (1 / 0.00437) * np.sign(e) * (np.exp(np.abs(e) / 9.2645) - 1)


def audfiltbw(fc):
    return 24.7 + fc / 9.265


def greenwood_place(f):
    """Relative distance from the apex (0 to 1) of the human cochlear place of frequency f (Greenwood, 1990)."""
    return np.log10(np.asarray(f) / 165.4 + 0.88) / 2.1
