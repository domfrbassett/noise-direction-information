"""The auditory-nerve stage (six heads, front and 90 deg azimuth) against stages 1 and 3 of the same heads:
thresholds of each code, per-head ratios across stages (medians and ranges), timing shares by spike-train frequency,
one ear, and the estimation checks.
Usage: python -m stages.stage2_heads [source, default stage2_sh/spectra_nder40]
Output: results/stage2_heads.json (results/stage2_heads_verhulst.json for stage2_sh/verhulst_nder40)
"""
import json
import sys

import numpy as np
from scipy import io

from dirinfo import matrices, paths
from stages.nerve import U, rate_code, schur, threshold
from stages.stage2_filters import HEADS
from stages.stage2_summary import REGIONS

OUTPUTS = {"stage2_sh/spectra_nder40": "stage2_heads.json", "stage2_sh/verhulst_nder40": "stage2_heads_verhulst.json"}
DIRS = {"front": (1, 0.0), "side": (7, 90.0)}


def th(J, ax):
    return float(threshold(J, U[ax]))


def main(source):
    src, out_file = paths.results(source), paths.results(OUTPUTS[source])
    d = matrices.load()
    heads = [int(h) for h in d["heads"]]
    rows = []
    checks = {k: [] for k in ("cov_h1", "cov_h2", "samehalf")}
    shares = {f"{lo}_{hi}": [] for lo, hi in REGIONS}
    for sid in HEADS:
        hi = heads.index(sid)
        for name, (k, a) in DIRS.items():
            z = io.loadmat(src / f"{sid:04d}_{k:02d}.mat")
            assert abs(float(z["az"].squeeze()) - a) < 1e-6 and abs(float(z["el"].squeeze())) < 1e-6
            Jr, Js = rate_code(z, "both"), z["Jx_both_all"].sum(0)
            codes = {"rate_and_timing": schur(Jr + Js), "timing": schur(Js), "rate": schur(Jr),
                     "one_ear": schur(rate_code(z, "left") + z["Jx_left_all"].sum(0))}
            j = int(np.where((d["az"] == a) & (d["el"] == 0))[0][0])
            J1, J3 = d["J1"][hi, j], d["G"][hi, j].sum(0)
            for ax in (("az", "el") if name == "front" else ("az",)):
                r = {"head": sid, "dir": name, "axis": ax, "stage1": th(J1, ax), "stage3": th(J3, ax)}
                r.update({c: th(J, ax) for c, J in codes.items()})
                rows.append(r)
            if name == "front":
                Jb = z["Jx_both_all"]; flo = z["freq_lo"].ravel(); tot = np.diag(Jb.sum(0))[:2]
                for lo, hi_ in REGIONS:
                    m = (flo >= lo) & (flo < hi_)
                    shares[f"{lo}_{hi_}"].append((np.diag(Jb[m].sum(0))[:2] / tot).tolist())
                for h in ("h1", "h2"):
                    checks[f"cov_{h}"].append((np.diag(z[f"Jx_both_{h}"].sum(0))[:2] / tot).tolist())
                same = np.diag((z["J1_both_all"] + z["J2_both_all"]).sum(0))[:2] / 2
                checks["samehalf"].append((same / tot).tolist())
    out = {"heads": HEADS, "rows": rows, "summary": {}}
    for name, ax in (("front", "az"), ("front", "el"), ("side", "az")):
        R = [r for r in rows if r["dir"] == name and r["axis"] == ax]
        get = lambda k: np.array([r[k] for r in R])
        key = f"{name}_{ax}"
        s = {c: {"median": float(np.median(get(c))), "range": [float(get(c).min()), float(get(c).max())]}
             for c in ("stage1", "rate_and_timing", "timing", "rate", "one_ear", "stage3")}
        for num, den in (("rate_and_timing", "stage1"), ("stage3", "rate_and_timing"), ("stage3", "stage1")):
            q = get(num) / get(den)
            s[f"{num}_over_{den}"] = {"median": float(np.median(q)), "range": [float(q.min()), float(q.max())],
                                      "information_ratio_median": float(np.median(q ** -2))}
        s["rate_information_share"] = float(np.median((get("rate_and_timing") / get("rate")) ** 2))
        s["one_ear_information_share"] = float(np.median((get("rate_and_timing") / get("one_ear")) ** 2))
        out["summary"][key] = s
    fz = {r["head"]: r for r in rows if r["dir"] == "front" and r["axis"] == "az"}
    sz = {r["head"]: r for r in rows if r["dir"] == "side" and r["axis"] == "az"}
    fe = {r["head"]: r for r in rows if r["dir"] == "front" and r["axis"] == "el"}
    for stage in ("stage1", "rate_and_timing", "rate", "stage3"):
        out["summary"][f"ratio_side_front_{stage}"] = float(np.median([sz[h][stage] / fz[h][stage] for h in HEADS]))
        out["summary"][f"ratio_vert_horiz_{stage}"] = float(np.median([fe[h][stage] / fz[h][stage] for h in HEADS]))
    out["timing_shares_front_az_el"] = {k: np.round(np.median(v, 0), 3).tolist() for k, v in shares.items()}
    out["checks_front_az_el"] = {k: np.round(np.median(v, 0), 3).tolist() for k, v in checks.items()}
    out_file.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1)[:4000])
    print(out["timing_shares_front_az_el"], out["checks_front_az_el"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "stage2_sh/spectra_nder40")
