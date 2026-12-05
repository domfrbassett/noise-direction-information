"""Auditory-nerve rates from the periphery model of Verhulst, Altoè and Vasilkov (2018), v1.2.

The model (github.com/HearingTechnology/Verhulstetal2018Model, UGent Academic License) is not distributed here.
VERHULST_DIR: its folder, with the tridiagonal solver built (tridiag.so, or tridiag.dll on Windows) and Poles.zip
unpacked. Settings are the model's defaults for normal hearing: 1000 sections, 100-kHz sampling, starting poles of
the Normal profile, velocity-dependent nonlinearity, 5% irregularities with seed 1. The rates are those of the
model's own driver (run_model2018.py): IHC potential decimated to 20 kHz, then the three fibre types.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss

FS = 100e3          # model sampling rate
DEC = 5             # decimation before the nerve stage
FS_AN = FS / DEC
_model = {}


class _Probes:
    """CFs at which the model stores its output, in the form its probe selection expects."""

    def __init__(self, f):
        self.f = [float(x) for x in f]
        self.size = len(self.f)

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        return self.f[i]

    def __eq__(self, other):
        return False if isinstance(other, str) else NotImplemented

    def __ne__(self, other):
        return True if isinstance(other, str) else NotImplemented


def load(model_dir=None):
    """Import the model from model_dir (default VERHULST_DIR) once per process."""
    if _model:
        return _model
    d = Path(model_dir or os.environ.get("VERHULST_DIR", "")).expanduser().resolve()
    if not (d / "cochlear_model2018.py").exists():
        raise FileNotFoundError(f"Verhulst et al. (2018) model not found in '{d}' (set VERHULST_DIR)")
    if not hasattr(np, "float"):
        np.float = float        # the model's probe selection uses the alias removed in NumPy 1.24
    sys.path.insert(0, str(d))
    import auditory_nerve2018
    import cochlear_model2018
    import inner_hair_cell2018
    _model.update(cochlea=cochlear_model2018.cochlea_model, ihc=inner_hair_cell2018, an=auditory_nerve2018,
                  poles=np.loadtxt(d / "Poles" / "Normal" / "StartingPoles.dat"))
    return _model


def an_rates(stim, cf):
    """Rates (spikes/s) of low, medium and high spontaneous-rate fibres, (3, len(cf), samples) at FS_AN, for a
    pressure signal stim (Pa) at FS; also the CFs of the sections used (nearest to cf)."""
    m = load()
    coch = m["cochlea"]()
    coch.init_model(np.asarray(stim, float), FS, 1000, _Probes(cf), sheraPo=m["poles"], Zweig_irregularities=1,
                    subject=1, IrrPct=0.05, non_linearity_type="vel")
    coch.solve()
    vm = m["ihc"].inner_hair_cell_potential(coch.Vsolution * 0.118, FS)
    vr = ss.decimate(vm, DEC, axis=0, n=30, ftype="fir")
    vr[0:5, :] = vm[0, 0]
    rates = np.stack([m["an"].auditory_nerve_fiber(vr, FS_AN, sr) * FS_AN for sr in (0, 1, 2)])
    return rates.transpose(0, 2, 1), np.asarray(coch.cf)
