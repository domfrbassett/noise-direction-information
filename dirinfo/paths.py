"""Locations of the input data and of the outputs, overridable by environment variables.

SONICOM_DIR       SONICOM HRTF dataset; the FreeFieldCompMinPhase 48 kHz SOFA files are found anywhere below it
LOCALISATION_CSV  localisation responses distributed with Barumerli et al. (2026), AXD_full_dataset_20260202.csv
RESULTS_DIR       outputs of the stages and analyses (default: results/ in the repository)
FIGURES_DIR       figures (default: figures/ in the repository)
AMT_DIR           Auditory Modeling Toolbox 1.6, for the nerve stage in Octave or MATLAB
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _dir(var: str, default: Path) -> Path:
    return Path(os.environ.get(var, default)).expanduser()


SONICOM = _dir("SONICOM_DIR", REPO / "data" / "sonicom")
LOCALISATION_CSV = _dir("LOCALISATION_CSV", REPO / "data" / "AXD_full_dataset_20260202.csv")
RESULTS = _dir("RESULTS_DIR", REPO / "results")
FIGURES = _dir("FIGURES_DIR", REPO / "figures")
AMT = _dir("AMT_DIR", REPO / "data" / "amt")


def sofa(sid: int) -> Path:
    """FreeFieldCompMinPhase 48 kHz SOFA file of SONICOM subject sid."""
    name = f"P{sid:04d}_FreeFieldCompMinPhase_48kHz.sofa"
    p = SONICOM / f"P{sid:04d}" / "HRTF" / "HRTF" / "48kHz" / name
    if p.exists():
        return p
    try:
        return next(SONICOM.rglob(name))
    except StopIteration:
        raise FileNotFoundError(f"{name} not found under {SONICOM} (set SONICOM_DIR)") from None


def results(*parts: str) -> Path:
    return RESULTS.joinpath(*parts)


def figure(name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / name
