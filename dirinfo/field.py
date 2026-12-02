"""DTF field used by the stages: the spherical-harmonic field (DTF_FIELD=sh, default) or barycentric
interpolation between measured directions (DTF_FIELD=bary)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import paths

KIND = os.environ.get("DTF_FIELD", "sh")
PARAMS = paths.REPO / "dirinfo" / "shfield_params.json"


def make(sid: int):
    if KIND == "sh":
        from .shfield import ShField
        return ShField(sid, **json.loads(PARAMS.read_text()))
    from .interp import HrtfInterpolator
    return HrtfInterpolator(sid)


def results_dir(name: str) -> Path:
    """results/<name> for the barycentric field; the SH field writes to results/<first part>_sh/<rest>."""
    if KIND == "bary":
        return paths.results(name)
    head, *rest = Path(name).parts
    return paths.results(f"{head}_sh", *rest)
