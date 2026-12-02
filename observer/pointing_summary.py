"""Summary of the pointing comparison (observer/pointing.py): per-model log-likelihood with one scale per listener,
and the contrasts expressed in each target's predicted principal frame (variance along the predicted major and minor
axes relative to prediction, and their correlation), with intervals from resampling listeners.
Usage: python -m observer.pointing_summary [results file, default pointing.npy]
"""
import json
import sys

import numpy as np

from dirinfo import paths

NBOOT = 2000
REPS = 2000
MIN_LOCAL = 50


def load(path):
    """Listeners' records, without the targets at which the simulated observer gives fewer than MIN_LOCAL local
    responses (no usable predicted covariance); returns the records and the number of targets and contrasts removed."""
    R, nt, nc = [], 0, 0
    for r in np.load(path, allow_pickle=True):
        ok = r["frac_sim_motor"] * REPS >= MIN_LOCAL
        keep = ok[r["tix"]]
        nt, nc = nt + int((~ok).sum()), nc + int((~keep).sum())
        R.append({**r, "contrasts": r["contrasts"][keep], "tix": r["tix"][keep]})
    return R, nt, nc


def models(r):
    """Predicted local covariances with motor scatter, after the same selection as the data, and the isotropic one."""
    return {"observer": r["C_sim_motor"], "bound": r["C_crb_motor"],
            "isotropic": np.repeat(np.eye(2)[None], len(r["targets"]), 0)}


def per_listener(r, S):
    """Log-likelihood at the scale MLE, and contrasts in the principal frame of S at their target (unit-scaled)."""
    c, t = r["contrasts"], r["tix"]
    lam, V = np.linalg.eigh(S[t])                                   # ascending: minor, major
    w = np.einsum("nji,nj->ni", V, c) / np.sqrt(lam)                # (minor, major) components, whitened
    q = np.sum(w ** 2, 1)
    s2 = q.mean() / 2
    ll = -0.5 * q.sum() / s2 - 0.5 * np.sum(np.log(np.linalg.det(S[t]))) - len(c) * (np.log(2 * np.pi) + np.log(s2))
    return ll, w / np.sqrt(s2)


def scale(r, S):
    """Scale MLE of one listener under model covariances S (per target)."""
    c, t = r["contrasts"], r["tix"]
    return np.einsum("ni,nij,nj->n", c, np.linalg.inv(S[t]), c).mean() / 2


def pooled(R):
    """Contrasts and scaled predictions of all listeners summed per target (targets at the pole left out)."""
    pool = {}
    for x in R:
        M = models(x)
        sc = {k: scale(x, M[k]) for k in ("observer", "bound")}
        for ti, (az, el) in enumerate(x["targets"]):
            c = x["contrasts"][x["tix"] == ti]
            if not len(c) or el == 90:
                continue
            a0 = (az + 180) % 360 - 180
            p = pool.setdefault((180.0 if a0 == -180 else a0, el), {"cc": 0, "n": 0, "observer": 0, "bound": 0})
            p["cc"] = p["cc"] + c.T @ c
            p["n"] += len(c)
            for k in ("observer", "bound"):
                p[k] = p[k] + len(c) * sc[k] * M[k][ti]
    return pool


def frame_stats(W):
    M = W.T @ W / len(W)
    return {"major_over_minor": M[1, 1] / M[0, 0], "corr": M[0, 1] / np.sqrt(M[0, 0] * M[1, 1])}


def main(path):
    R, nt, nc = load(path)
    out = {"removed_targets": nt, "removed_contrasts": nc, "listeners": len(R),
           "contrasts": int(sum(len(r["contrasts"]) for r in R)),
           "responses": int(sum(r["n_resp"].sum() for r in R)), "local": int(sum(r["n_local"].sum() for r in R))}
    rng = np.random.default_rng(0)
    LL = {}
    for name in ("observer", "bound", "isotropic"):
        ll, W = zip(*[per_listener(r, models(r)[name]) for r in R])
        LL[name] = np.array(ll)
        st = frame_stats(np.vstack(W))
        boot = [frame_stats(np.vstack([W[i] for i in rng.integers(0, len(R), len(R))])) for _ in range(NBOOT)]
        out[name] = {"loglik": float(LL[name].sum()), **{k: float(v) for k, v in st.items()},
                     **{f"{k}_ci": np.percentile([b[k] for b in boot], [2.5, 97.5]).tolist() for k in st}}
    for a in ("observer", "bound"):
        dl = LL[a] - LL["isotropic"]
        out[f"dloglik_{a}_vs_isotropic"] = {"total": float(dl.sum()), "listeners_better": int((dl > 0).sum())}
    dl = LL["observer"] - LL["bound"]
    out["dloglik_observer_vs_bound"] = {"total": float(dl.sum()), "listeners_better": int((dl > 0).sum())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(paths.results(sys.argv[1] if len(sys.argv) > 1 else "pointing.npy"))
