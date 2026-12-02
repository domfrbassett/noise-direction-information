"""Responses of the localisation observer at the 96 grid directions, and its Fisher matrix.

For each head and direction, MAP and ML estimates (no motor scatter) at the direction and at four neighbours per
offset (for the bias Jacobian A). Templates are the global Fibonacci grid plus a dense patch spanning the direction's
J_obs^-1 ellipse, so the template spacing does not limit the responses. The likelihood is evaluated for all templates
at once in whitened coordinates. Parameters are each listener's own fit (results/listener_fits.csv).
Usage: python -m observer.simulate [--subjects ID ...] [--noise-scale K] [--steps D ...] [--global-only] [--out DIR]
Output: results/<DIR>/P####.npz (default DIR: observer)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from dirinfo import hrtf, paths  # noqa: E402
from dirinfo import observer as ob  # noqa: E402


def run(job):
    sid, out_dir, reps, fine_n, steps, noise_scale, global_only = job
    out = out_dir / f"P{sid:04d}.npz"
    if out.exists():
        return sid, "exists"
    t0 = time.time()
    params, sigma_motor = ob.listener_params(sid, noise_scale)
    bl = ob.make_listener(sid, params, sigma_motor)
    field = ob.CueField(bl.target)
    sigma, Us, L = ob.whitening(bl)
    sinv = 1.0 / np.diag(sigma)

    glob_xyz = ob.fibonacci(fine_n)
    glob_w = field(glob_xyz) @ Us
    r0, azel = ob.grid_directions()
    nd, ns = len(r0), len(steps)
    nt = 1 + 4 * ns
    d = np.radians(ob.FD)

    res = {k: [] for k in ("g", "targets", "patch_n")}
    for est in ("map", "ml"):
        for k in ("resp", "means", "local", "C"):
            res[f"{k}_{est}"] = []
    for i, r in enumerate(r0):
        u1, u2 = ob.basis(r)
        f = field(ob.exp_map(r, np.array([u1 * d, -u1 * d, u2 * d, -u2 * d])))
        J = np.stack([(f[0] - f[1]) / (2 * d), (f[2] - f[3]) / (2 * d)], -1)
        g = J.T @ (sinv[:, None] * J)                                       # rad^-2
        lam, V = np.linalg.eigh(np.linalg.inv(g))
        sd = np.degrees(np.sqrt(lam))                                       # threshold sd along the eigenvectors

        patch = ob.patch_templates(r, u1, u2, sd, V, np.minimum(ob.PATCH_K * sd + max(steps), ob.LOCAL))
        if global_only:
            patch = patch[:0]
        tmpl = np.vstack([glob_xyz, patch])
        mw = np.vstack([glob_w, field(patch) @ Us])
        el = np.degrees(np.arcsin(np.clip(tmpl[:, 2], -1, 1)))
        off_ml = -0.5 * np.sum(mw ** 2, 1)
        off_map = off_ml - 0.5 * (el / params["sigma_prior"]) ** 2

        # centre, then +-u1 and +-u2 at each step
        tg = np.array([r] + [ob.exp_map(r, (sg * np.radians(st) * u)[None])[0]
                             for st in steps for u in (u1, u2) for sg in (1, -1)])
        tf = field(tg)
        rng = np.random.default_rng([sid, i])
        idx = {"map": np.empty((nt, reps), np.int64), "ml": np.empty((nt, reps), np.int64)}
        for t in range(nt):
            for b0 in range(0, reps, ob.BLOCK):
                nb = min(ob.BLOCK, reps - b0)
                xs = tf[t] + rng.normal(size=(nb, len(sinv))) @ L.T
                S = (xs @ Us) @ mw.T
                idx["map"][t, b0:b0 + nb] = np.argmax(S + off_map, 1)
                idx["ml"][t, b0:b0 + nb] = np.argmax(S + off_ml, 1)
        for est in ("map", "ml"):
            resp = tmpl[idx[est]]                                           # (nt, reps, 3)
            means, frac, C = np.full((nt, 2), np.nan), np.zeros(nt), np.full((2, 2), np.nan)
            for t in range(nt):
                loc = ob.local_mask(resp[t], tg[t])
                frac[t] = loc.mean()
                if loc.sum() > 2:
                    x = ob.log_map(r, u1, u2, resp[t][loc])
                    means[t] = x.mean(0)
                    if t == 0:
                        C = np.cov(x.T)
            res[f"resp_{est}"].append(resp[0].astype(np.float32))
            res[f"means_{est}"].append(means)
            res[f"local_{est}"].append(frac)
            res[f"C_{est}"].append(C)
        res["g"].append(g)
        res["targets"].append(tg)
        res["patch_n"].append(len(patch))

    res = {k: np.array(v) for k, v in res.items()}
    for est in ("map", "ml"):
        mn = res[f"means_{est}"][:, 1:].reshape(nd, ns, 2, 2, 2)           # (direction, step, axis, sign, coordinate)
        res[f"A_{est}"] = ((mn[:, :, :, 0] - mn[:, :, :, 1]) / (2 * np.array(steps))[None, :, None, None]
                           ).transpose(1, 0, 3, 2)                          # (step, direction, coordinate, axis)
    res.update({"azel": azel, "steps": np.array(steps), "subject": sid,
                "params": json.dumps({**params, "sigma_motor": sigma_motor, "band": list(ob.BAND), "steps": steps,
                                      "fd": ob.FD, "reps": reps, "fine": fine_n, "local": ob.LOCAL,
                                      "polar_lat": ob.POLAR_LAT, "patch_k": ob.PATCH_K, "patch_h": ob.PATCH_H})})
    np.savez(out, **res)
    return sid, f"{time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", type=int, nargs="*", default=list(hrtf.LISTENERS_34))
    ap.add_argument("--out", default="observer", help="folder under results/")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--fine", type=int, default=ob.FINE)
    ap.add_argument("--steps", type=float, nargs="+", default=[1.0, 2.0], help="target offsets (deg) for A")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="factor on all three noise constants")
    ap.add_argument("--global-only", action="store_true", help="templates on the global grid only, no patches")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    out = paths.results(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, out, a.reps, a.fine, a.steps, a.noise_scale, a.global_only) for s in a.subjects]
    with Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(run, jobs):
            print(f"P{sid:04d}  {msg}", flush=True)


if __name__ == "__main__":
    main()
