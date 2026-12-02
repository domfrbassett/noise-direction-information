"""Listeners' pointing responses against the predicted shapes of their local scatter (own-HRTF condition).

Per listener and target: local responses (within the great-circle limit, no quadrant errors) in tangent coordinates
at the target, reduced to Helmert contrasts, which under a model with covariance Sigma_t are independent
N(0, s^2 Sigma_t) with one scale s per listener. Predictions, simulated at each listener's targets from the listener's
own HRTFs and fitted parameters: the observer's MAP responses with von Mises-Fisher motor scatter, and the bound
J_obs^-1 (Gaussian samples in the tangent plane) with the same scatter, each selected as for the data.
Usage: python -m observer.pointing [--local DEG] [--jobs N]
Output: results/pointing.npy (results/pointing_local<DEG>.npy for another limit)
"""
import argparse
import contextlib
import io
from multiprocessing import Pool

import numpy as np
import pandas as pd

from dirinfo import observer as ob
from dirinfo import paths

REPS = 2000
BOUND_REPS = 20000


def helmert(x):
    """n-1 orthonormal contrasts of the rows of x (n, 2)."""
    n = len(x)
    H = np.zeros((n - 1, n))
    for k in range(1, n):
        H[k - 1, :k] = 1.0
        H[k - 1, k] = -k
        H[k - 1] /= np.sqrt(k * (k + 1))
    return H @ x


def predicted(sid, targets, limit):
    """At each target (deg^2): local covariance of the simulated MAP responses without and with motor scatter, the
    bound J^-1, and the local covariance of bound samples with motor scatter; fractions of local simulated responses
    without and with motor scatter."""
    params, sigma_motor = ob.listener_params(sid)
    bl = ob.make_listener(sid, params, sigma_motor)
    field = ob.CueField(bl.target)
    sigma, Us, L = ob.whitening(bl)
    sinv = 1.0 / np.diag(sigma)
    glob_xyz = ob.fibonacci(ob.FINE)
    glob_w = field(glob_xyz) @ Us
    d = np.radians(ob.FD)
    kappa = ob.sigma_to_kappa(sigma_motor)
    C_sim, C_crb, frac, C_sim_m, C_crb_m, frac_m = [], [], [], [], [], []
    for i, r in enumerate(targets):
        u1, u2 = ob.basis(r)
        f = field(ob.exp_map(r, np.array([u1 * d, -u1 * d, u2 * d, -u2 * d])))
        J = np.stack([(f[0] - f[1]) / (2 * d), (f[2] - f[3]) / (2 * d)], -1)
        crb = np.degrees(1.0) ** 2 * np.linalg.inv(J.T @ (sinv[:, None] * J))
        lam, V = np.linalg.eigh(crb)
        sd = np.sqrt(lam)
        patch = ob.patch_templates(r, u1, u2, sd, V, np.minimum(ob.PATCH_K * sd, limit))
        tmpl = np.vstack([glob_xyz, patch])
        mw = np.vstack([glob_w, field(patch) @ Us])
        el = np.degrees(np.arcsin(np.clip(tmpl[:, 2], -1, 1)))
        off = -0.5 * np.sum(mw ** 2, 1) - 0.5 * (el / params["sigma_prior"]) ** 2
        tf = field(r[None])[0]
        rng = np.random.default_rng([sid, i])
        idx = np.empty(REPS, np.int64)
        for b0 in range(0, REPS, ob.BLOCK):
            nb = min(ob.BLOCK, REPS - b0)
            xs = tf + rng.normal(size=(nb, len(sinv))) @ L.T
            idx[b0:b0 + nb] = np.argmax((xs @ Us) @ mw.T + off, 1)
        resp = tmpl[idx]
        loc = ob.local_mask(resp, r, limit)
        C_sim.append(np.cov(ob.log_map(r, u1, u2, resp[loc]).T))
        C_crb.append(crb)
        frac.append(loc.mean())
        rm = ob.vmf_perturb(resp, kappa, rng)
        locm = ob.local_mask(rm, r, limit)
        C_sim_m.append(np.cov(ob.log_map(r, u1, u2, rm[locm]).T))
        frac_m.append(locm.mean())
        g = np.radians(rng.multivariate_normal(np.zeros(2), crb, BOUND_REPS))
        pb = ob.vmf_perturb(ob.exp_map(r, g[:, :1] * u1 + g[:, 1:] * u2), kappa, rng)
        C_crb_m.append(np.cov(ob.log_map(r, u1, u2, pb[ob.local_mask(pb, r, limit)]).T))
    return (np.array(C_sim), np.array(C_crb), np.array(frac), np.array(C_sim_m), np.array(C_crb_m), np.array(frac_m),
            sigma_motor)


def listener(job):
    sid, tbl, limit = job
    tg = tbl[["azi_target", "ele_target"]].drop_duplicates().to_numpy(float)
    R = ob.unit(tg[:, 0], tg[:, 1])
    with contextlib.redirect_stderr(io.StringIO()):
        C_sim, C_crb, frac, C_sim_m, C_crb_m, frac_m, sm = predicted(sid, R, limit)
    contrasts, tix, n_resp, n_local = [], [], [], []
    for t, (az, el) in enumerate(tg):
        rows = tbl[(tbl.azi_target == az) & (tbl.ele_target == el)]
        p = ob.unit(rows.azi_response.to_numpy(float), rows.ele_response.to_numpy(float))
        loc = ob.local_mask(p, R[t], limit)
        n_resp.append(len(p))
        n_local.append(int(loc.sum()))
        if loc.sum() >= 2:
            u1, u2 = ob.basis(R[t])
            c = helmert(ob.log_map(R[t], u1, u2, p[loc]))
            contrasts.append(c)
            tix.append(np.full(len(c), t))
    return dict(sid=sid, targets=tg, C_sim=C_sim, C_crb=C_crb, frac_sim=frac, C_sim_motor=C_sim_m,
                C_crb_motor=C_crb_m, frac_sim_motor=frac_m, sigma_motor=sm, n_resp=np.array(n_resp),
                n_local=np.array(n_local), contrasts=np.vstack(contrasts), tix=np.concatenate(tix))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", type=float, default=ob.LOCAL, help="great-circle limit of local responses (deg)")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    d = pd.read_csv(paths.LOCALISATION_CSV)
    m = d[d.condition == "Measured"]
    sids = sorted(int(p[1:]) for p in m.participant.unique())
    work = [(sid, m[m.participant == f"P{sid:04d}"], a.local) for sid in sids]
    with Pool(a.jobs) as pool:
        res = sorted(pool.imap_unordered(listener, work), key=lambda r: r["sid"])
    name = "pointing.npy" if a.local == ob.LOCAL else f"pointing_local{a.local:g}.npy"
    np.save(paths.results(name), np.array(res, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
