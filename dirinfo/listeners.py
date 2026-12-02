"""Fitted parameters of the 34 listeners (two-stage fit, positive spectral gradients, 0.7-16 kHz;
observer/fit_listeners.py)."""
from __future__ import annotations

import pandas as pd

from . import paths
from .hrtf import LISTENERS_34

FITS = paths.results("listener_fits.csv")


def fits() -> pd.DataFrame:
    d = pd.read_csv(FITS)
    d["sid"] = d["subject"].str[1:].astype(int)
    assert sorted(d["sid"]) == sorted(LISTENERS_34) and d["success"].astype(str).str.lower().eq("true").all()
    return d.set_index("sid").loc[list(LISTENERS_34)]


def sigma_mon() -> dict[int, float]:
    return fits()["sigma_spectral"].to_dict()

