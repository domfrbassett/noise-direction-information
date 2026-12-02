"""Quadrant errors (polar error above 90 deg, targets within 80 deg of the median plane) of the observer (simulated
MAP responses with the von Mises-Fisher motor scatter of the head's listener, 96 directions per head) and of the 34
listeners (own-HRTF condition): overall at directions off the median and interaural planes (azimuth not a multiple of
90 deg), at the ten horizontal directions common to both grids (multiples of 30 deg except +-90 deg), and Spearman
correlations across those directions and across listeners.
Usage: python -m observer.quadrant_errors [results folder, default observer]
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dirinfo import observer as s3
from dirinfo import paths
from dirinfo.pge import sigma_to_kappa


def quadrant(t, p):
    """t (..., 3) targets, p (..., 3) responses."""
    dp = np.degrees(np.arctan2(p[..., 2], p[..., 0]) - np.arctan2(t[..., 2], t[..., 0]))
    lat = np.degrees(np.arcsin(np.clip(t[..., 1], -1, 1)))
    return (np.abs((dp + 180) % 360 - 180) > 90) & (np.abs(lat) < 80)


def main(folder, csv):
    H = [a for a in range(0, 360, 30) if a not in (90, 270)]
    obs, obs_h = {}, []
    for f in sorted(folder.glob("P*.npz")):
        d = np.load(f)
        az, el = d["azel"].T
        t = s3.unit(az, el)
        kappa = sigma_to_kappa(json.loads(str(d["params"]))["sigma_motor"])
        rng = np.random.default_rng(int(d["subject"]))
        p = d["resp_map"].astype(float)
        p = s3.vmf_perturb(p.reshape(-1, 3), kappa, rng).reshape(p.shape)
        q = quadrant(t[:, None], p)
        off = az % 90 != 0
        obs[int(d["subject"])] = q[off].mean()
        obs_h.append([q[(az == a) & (el == 0)].mean() for a in H])
    obs_h = np.array(obs_h)
    m = pd.read_csv(csv)
    m = m[m.condition == "Measured"].copy()
    m["az"] = m.azi_target % 360
    m["q"] = quadrant(s3.unit(m.azi_target.values, m.ele_target.values),
                      s3.unit(m.azi_response.values, m.ele_response.values))
    m["sid"] = m.participant.str[1:].astype(int)
    off = m[m.az % 90 != 0]
    lis = off.groupby("sid").q.mean()
    hd = m[(m.ele_target == 0) & m.az.isin(H)].groupby("az").q.mean().reindex(H)
    print(f"heads {len(obs)}; observer off-plane {100 * np.mean(list(obs.values())):.1f}% (pooled over heads), "
          f"listeners {100 * off.q.mean():.1f}%")
    print(f"ten horizontal: observer {100 * obs_h.mean():.1f}%, listeners {100 * hd.mean():.1f}%")
    print("per direction observer:", dict(zip(H, np.round(100 * obs_h.mean(0), 1))))
    print("per direction listeners:", dict(zip(H, np.round(100 * hd.values, 1))))
    sids = sorted(obs)
    rd = spearmanr(obs_h.mean(0), hd.values)
    rl = spearmanr([obs[s] for s in sids], [lis[s] for s in sids])
    print(f"Spearman across directions {rd[0]:.2f} (p {rd[1]:.3f}), across listeners {rl[0]:.2f} (p {rl[1]:.1e})")


if __name__ == "__main__":
    main(paths.results(sys.argv[1] if len(sys.argv) > 1 else "observer"), paths.LOCALISATION_CSV)
