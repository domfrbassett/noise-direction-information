"""Register of the numbers quoted in the paper: each with the stored result it comes from, the stored value, and
whether the value rounds to the number as printed. Values are read from results/ or derived from the stored
matrices; nothing is recomputed from the models.
Usage: python -m checks.paper_numbers PAPER.tex [--out register.csv]
Output: the register as CSV (default results/paper_numbers.csv); rows that fail are printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy import io

from dirinfo import hrtf, listeners, paths
from stages import stage3_summary as s3

R = paths.RESULTS


def js(name):
    return json.loads((R / name).read_text())


def thr(J, u):
    return float(np.degrees(np.einsum("i,...ij,j->...", u, J, u) ** -0.5))


def derived():
    """Statistics that no stored summary holds, from the stored stage-1 and stage-3 matrices."""
    U = {"az": np.array([1.0, 0.0]), "el": np.array([0.0, 1.0])}
    th = lambda J, u: np.degrees(np.einsum("i,...ij,j->...", u, J, u) ** -0.5)
    out = {}
    r1 = {k: [] for k in U}
    for s in hrtf.LISTENERS_34:
        J = np.load(R / "stage1_sh" / f"{s:04d}.npz")["J"][:, :, 1, 3, 0]
        for k, u in U.items():
            r1[k].append(th(J[:, 1], u) / th(J[:, 0], u))
    for k, v in r1.items():
        v = np.concatenate(v)
        out[f"s1_d1_d05_{k}"] = (np.median(v), np.percentile(v, 99), int(np.sum(np.abs(v - 1) > 0.25)), v.size)
    own = listeners.sigma_mon()
    r3 = {k: [] for k in U}
    fe = {k: [] for k in U}
    side, front = [], []
    for s in hrtf.LISTENERS_34:
        z = np.load(R / "stage3_sh" / f"{s:04d}.npz")
        q, e, _ = s3.head_thresholds(z, own[s])
        n0 = int(np.where((z["az"] == 0) & (z["el"] == 0))[0][0])
        n90 = int(np.where((z["az"] == 90) & (z["el"] == 0))[0][0])
        for k in U:
            r3[k].append(q[k][:, 1] / q[k][:, 0])
            fe[k].append(q[k][:, 1] / e[k])
        side.append(e["az"][n90] / q["az"][n90, 1])
        front.append((q["az"][n0, 1], e["az"][n0]))
    for k in U:
        v = np.concatenate(r3[k])
        out[f"s3_d1_d05_{k}"] = (np.median(v), np.percentile(v, 99), int(np.sum(np.abs(v - 1) > 0.25)), v.size)
        v = np.concatenate(fe[k])
        out[f"s3_fisher_exact_{k}"] = (np.median(v), np.percentile(v, 5), np.percentile(v, 95))
    out["s3_side_exact_fisher"] = float(np.median(side))
    front = np.array(front)
    out["s3_front_az_range"] = (front[:, 0].min(), front[:, 0].max(), front[:, 1].min(), front[:, 1].max())
    return out


def field_cv():
    z = np.load(R / "field_cv_ring.npz")
    el = np.round(np.degrees(np.arcsin(np.clip(z["r"][:, 2], -1, 1))))
    m = (el >= -30) & (el <= 60)
    io_, il = list(z["orders"]).index(35), int(np.argmin(np.abs(np.log(z["lams"] / 1e-3))))
    ring = [np.nanmedian(z["e_mag"][:, io_, il][:, m]), np.nanpercentile(z["e_mag"][:, io_, il][:, m], 95),
            1e6 * np.nanmedian(z["e_itd"][:, io_, il][:, m]), np.nanmedian(z["b_mag"][:, m]),
            np.nanpercentile(z["b_mag"][:, m], 95), 1e6 * np.nanmedian(z["b_itd"][:, m])]
    z = np.load(R / "field_cv_random_high.npz")
    io_ = list(z["orders"]).index(35)
    rnd = {}
    for lam in (1e-3, 1e-4):
        il = int(np.argmin(np.abs(np.log(z["lams"] / lam))))
        e = z["e_mag"][:, io_, il]
        rnd[lam] = [np.nanmedian(e), np.nanpercentile(e, 95), 1e6 * np.nanmedian(z["e_itd"][:, io_, il])]
    rnd["bary"] = [np.nanmedian(z["b_mag"]), np.nanpercentile(z["b_mag"], 95), 1e6 * np.nanmedian(z["b_itd"])]
    return ring, rnd


def order_sweep():
    D = [np.load(f) for f in sorted((R / "order_sweep").glob("P*.npz"))]
    o, azel = list(D[0]["orders"]), D[0]["azel"]
    ix = lambda a, e: int(np.where((azel[:, 0] == a) & (azel[:, 1] == e))[0][0])
    cv = np.median([d["cv_rms"] for d in D], 0)
    ex = lambda i, k: np.median([np.nanmean(d["exact"][:, i][:, 2 * k:2 * k + 2], 1) for d in D], 0)
    qd = lambda i, k: np.median([d["g"][:, i, k, k] ** -0.5 for d in D], 0)
    return o, cv, ex(ix(0, 0), 1), ex(ix(90, 0), 0), qd(ix(0, 0), 1)


def bounds():
    r2d = 180 / np.pi
    resp, hcr = [], []
    for f in sorted((R / "observer").glob("P*.npz")):
        d, h = np.load(f), np.load(R / "hcr" / f.name)
        rr = np.full((len(d["azel"]), 2), np.nan)
        for i in range(len(rr)):
            lam, V = np.linalg.eigh(np.linalg.inv(d["g"][i]) * r2d ** 2)
            if np.all(np.isfinite(d["C_map"][i])):
                rr[i] = [V[:, k] @ d["C_map"][i] @ V[:, k] / lam[k] for k in range(2)]
        resp.append(rr)
        hcr.append(h["hcr"] / h["crb"])
    return np.nanmedian(resp, 0), np.median(hcr, 0), d["azel"]


def entries():
    """(location, text in the paper, printed value, stored value, source)."""
    E = []
    add = lambda loc, text, printed, value, src: E.append((loc, text, printed, float(value), src))
    pct = lambda x: 100 * x

    # stage 1
    c = js("stage1_sh_summary.json")["cells"]
    b = "delta1_noise+0_spectrum10"
    s1 = "stage1_sh_summary.json cells/" + b
    add("abstract, 3.1", r"thresholds of $0.00048^\circ$ in azimuth", "0.00048", c[b]["horizontal_az"]["0"], s1 + "/horizontal_az/0")
    add("abstract, 3.1", r"and $0.0034^\circ$ in elevation", "0.0034", c[b]["median_el_front"]["0"], s1 + "/median_el_front/0")
    add("3.1", r"$0.0048^\circ$ in azimuth at", "0.0048", c[b]["horizontal_az"]["90"], s1 + "/horizontal_az/90")
    add("3.1", r"and $0.00092^\circ$ along", "0.00092", c[b]["front_oblique60"], s1 + "/front_oblique60")
    for k, p in (("az90_az0", "9.95"), ("vert_horiz_front", "7.21"), ("oblique60_horiz_front", "1.93"),
                 ("az45_az0", "1.67")):
        add("3.1, Table 1", p, p, c[b]["ratios"][k], s1 + "/ratios/" + k)
    a05, a2 = c["delta0.5_noise+0_spectrum10"], c["delta2_noise+0_spectrum10"]
    worst05 = max(abs(a05[g][d] / c[b][g][d] - 1) for g, d in (("horizontal_az", "0"), ("median_el_front", "0"),
                                                               ("horizontal_az", "90")))
    worst2 = max(abs(a2[g][d] / c[b][g][d] - 1) for g, d in (("horizontal_az", "0"), ("median_el_front", "0"),
                                                             ("horizontal_az", "90")))
    add("3.1", "change by less than 1\\%", "1", pct(worst05) if worst05 < 0.01 else 99, "stage1 summary, delta 0.5 against 1 (bound)")
    add("3.1", "by at most 2.5\\%", "2.5", pct(worst2), "stage1 summary, delta 2 against 1, largest change")
    k0 = c["delta1_noise+0_known"]["monaural_share_front"]
    k20 = c["delta1_noise+0_spectrum20"]["monaural_share_front"]
    add("3.1", "carries 0.0007\\% of the information", "0.0007", pct(k0["az"]), s1.replace(b, "delta1_noise+0_known") + "/monaural_share_front/az")
    add("3.1", "and 0.04\\% of that in elevation", "0.04", pct(k0["el"]), "known/monaural_share_front/el")
    add("3.1", "(0.0001\\%", "0.0001", pct(k20["az"]), "spectrum20/monaural_share_front/az")
    add("3.1", "and 0.01\\% with band gains", "0.01", pct(k20["el"]), "spectrum20/monaural_share_front/el")
    for nz, p in (("-10", "0.004"), ("+0", "0.04"), ("+10", "0.37")):
        add("3.1", f"{p}\\%", p, pct(c[f"delta1_noise{nz}_known"]["monaural_share_front"]["el"]), f"delta1_noise{nz}_known monaural el")
    lo, hi = c["delta1_noise-10_known"], c["delta1_noise+10_known"]
    for ax, g, p in (("el", "median_el_front", "2"), ("az", "horizontal_az", "6")):
        tot = (hi[g]["0"] / lo[g]["0"]) ** 2
        add("3.1", f"changes by {p}\\%" if ax == "el" else f"and {p}\\% in azimuth", p,
            pct(lo["monaural_share_front"][ax] * tot / hi["monaural_share_front"][ax] - 1), "one-ear information, noise -10 against +10 dB")
    bands = js("stage1_sh_maps.json")["bands"]["front"]
    add("3.1", "99.8\\% in azimuth", "99.8", pct(bands["azimuth"]["share_above_1500hz"]), "stage1_sh_maps.json bands/front/azimuth")
    add("3.1", "99.7\\% in", "99.7", pct(bands["elevation"]["share_above_1500hz"]), "stage1_sh_maps.json bands/front/elevation")
    d = derived()
    for k, (pm, p99) in (("az", ("1.000", "1.010")), ("el", ("1.001", "1.018"))):
        add("2.2", f"{pm}", pm, d[f"s1_d1_d05_{k}"][0], "stage1_sh, delta 1 / delta 0.5 thresholds, median")
        add("2.2", f"{p99}", p99, d[f"s1_d1_d05_{k}"][1], "the same, 99th percentile")
    add("2.2", "in 5 of the 13\\,056", "5", d["s1_d1_d05_az"][2] + d["s1_d1_d05_el"][2], "the same, cases beyond 25%")

    # field and order sweep
    ring, rnd = field_cv()
    for p, v, t in (("1.18", ring[0], "1.18~dB"), ("2.88", ring[1], "2.88~dB"), ("10.4", ring[2], "10.4~\\textmu s"),
                    ("1.28", ring[3], "1.28~dB"), ("2.95", ring[4], "2.95~dB"), ("11.7", ring[5], "11.7~\\textmu s")):
        add("2.2", t, p, v, "field_cv_ring.npz, order 35, lambda 1e-3, held-out rings -30 to 60 deg")
    for p, v, t in (("0.42", rnd[1e-3][0], "0.42~dB"), ("2.09", rnd[1e-3][1], "2.09~dB"), ("3.1", rnd[1e-3][2], "3.1~\\textmu s"),
                    ("0.32", rnd["bary"][0], "0.32~dB"), ("2.01", rnd["bary"][1], "2.01~dB"), ("2.7", rnd["bary"][2], "2.7~\\textmu s"),
                    ("0.29", rnd[1e-4][0], "(0.29~dB"), ("2.02", rnd[1e-4][1], "2.02~dB and 1.8"), ("1.8", rnd[1e-4][2], "1.8~\\textmu s)")):
        add("2.2", t, p, v, "field_cv_random_high.npz, order 35")
    z = np.load(R / "field_cv_ring.npz")
    el_ = np.round(np.degrees(np.arcsin(np.clip(z["r"][:, 2], -1, 1))))
    m_ = (el_ >= -30) & (el_ <= 60)
    io_, il_ = list(z["orders"]).index(35), int(np.argmin(np.abs(np.log(z["lams"] / 1e-4))))
    for p, v, t in (("1.21", np.nanmedian(z["e_mag"][:, io_, il_][:, m_]), "$10^{-4}$: 1.21~dB"),
                    ("3.01", np.nanpercentile(z["e_mag"][:, io_, il_][:, m_], 95), "3.01~dB and 11.1"),
                    ("11.1", 1e6 * np.nanmedian(z["e_itd"][:, io_, il_][:, m_]), "11.1~\\textmu s).")):
        add("2.2", t, p, v, "field_cv_ring.npz, order 35, lambda 1e-4")
    o, cv, exel, ex90, qel = order_sweep()
    for order, p in ((6, "1.48"), (20, "0.96"), (30, "1.07"), (44, "0.99")):
        add("2.1", p, p, cv[o.index(order)], f"order_sweep, median cv_rms, order {order}")
    sel = [exel[o.index(n)] for n in (15, 20, 25, 30, 35, 44)]
    add("2.1", "at $4.3$ to", "4.3", min(sel), "order_sweep, exact elevation threshold in front, orders 15-44, min")
    add("2.1", "$4.5^\\circ$, and", "4.5", max(sel), "the same, max")
    add("2.1", "($4.1^\\circ$ at order 30", "4.1", ex90[o.index(30)], "order_sweep, exact azimuth threshold at 90 deg")
    add("2.1", "$3.7^\\circ$ at order 44", "3.7", ex90[o.index(44)], "the same, order 44")
    add("2.1", "$10.4^\\circ$", "10.4", qel[o.index(6)], "order_sweep, Fisher elevation threshold in front, order 6")

    # nerve checks
    z = io.loadmat(R / "heinz2001_zilany.mat")
    fq, lv = z["freq"], z["level"]
    low = fq[:, 0] < 2000
    add("2.4", "0.0027--0.0042~Hz", "0.0027", fq[low, 1].min(), "heinz2001_zilany.mat freq, all-information, below 2 kHz")
    add("2.4", "0.0027--0.0042~Hz", "0.0042", fq[low, 1].max(), "the same, max")
    add("2.4", "to 1.9~Hz at 10~kHz", "1.9", fq[-1, 1], "heinz2001_zilany.mat freq, 10 kHz")
    w = 100 * fq[:, 2] / fq[:, 0]
    add("2.4", "0.06--0.24\\%", "0.06", w.min(), "heinz2001_zilany.mat rate-place Weber fraction, min")
    add("2.4", "0.06--0.24\\%", "0.24", w.max(), "the same, max")
    for i, p in ((0, "0.054"), (2, "0.032")):
        add("2.4", p, p, lv[i, 1], f"heinz2001_zilany.mat level {lv[i, 0]:g} dB, all-information")
    for i, p in ((0, "0.17"), (2, "0.11")):
        add("2.4", p, p, lv[i, 2], f"heinz2001_zilany.mat level {lv[i, 0]:g} dB, rate-place")
    h = js("heinz2001_verhulst.json")
    hf = [r for r in h["frequency"] if r["f_hz"] < 2000]
    add("2.4", "0.006--0.014~Hz", "0.006", min(r["all_information_hz"] for r in hf), "heinz2001_verhulst.json frequency, below 2 kHz")
    add("2.4", "0.006--0.014~Hz", "0.014", max(r["all_information_hz"] for r in hf), "the same, max")
    add("2.4", "rising to 2.1~Hz", "2.1", h["frequency"][-1]["all_information_hz"], "heinz2001_verhulst.json frequency, 10 kHz")
    wv = [100 * r["rate_place_weber"] for r in h["frequency"]]
    add("2.4", "0.08--0.15\\%", "0.08", min(wv), "heinz2001_verhulst.json rate-place Weber, min")
    add("2.4", "0.08--0.15\\%", "0.15", max(wv), "the same, max")
    for r, pa, pr in zip(h["level"], ("0.15", "0.055", "0.048", "0.020", "0.027"), ("0.30", "0.074", "0.081", "0.030", "0.067")):
        add("2.4", pa, pa, r["all_information_db"], f"heinz2001_verhulst.json level {r['level_db']} dB, all-information")
        add("2.4", pr, pr, r["rate_place_db"], f"heinz2001_verhulst.json level {r['level_db']} dB, rate-place")

    # stage 2, both models
    for name, f, tab in (("first", "stage2_heads.json", "Zilany"), ("second", "stage2_heads_verhulst.json", "Verhulst")):
        S = js(f)["summary"]
        for key in ("front_az", "front_el", "side_az"):
            for code in ("rate_and_timing", "timing", "rate", "one_ear"):
                m = S[key][code]
                add("Table 2", f"{tab} {code} {key}", None, m["median"], f"{f} summary/{key}/{code}/median")
                add("Table 2", f"{tab} {code} {key} lo", None, m["range"][0], f"{f} range")
                add("Table 2", f"{tab} {code} {key} hi", None, m["range"][1], f"{f} range")
    Z, V = js("stage2_heads.json"), js("stage2_heads_verhulst.json")
    zs, vs = Z["summary"], V["summary"]
    st = lambda k, c, i=None: zs[k][c]["median"] if i is None else zs[k][c]["range"][i]
    for k, t in (("front_az", "0.0004"), ("front_el", "0.0033"), ("side_az", "0.0053")):
        p = "0.00040" if k == "front_az" else t
        add("Table 2", f"& {p} (", p, st(k, "stage1"), f"stage2_heads.json summary/{k}/stage1")
    for k, p, lo, hi in (("front_az", "1.51", "1.32", "1.79"), ("front_el", "5.0", "3.9", "5.6"), ("side_az", "4.8", "4.0", "13.1")):
        add("Table 2", f"{p} ({lo}--{hi})", p, st(k, "stage3"), f"stage2_heads.json summary/{k}/stage3")
        add("Table 2", f"{p} ({lo}--{hi})", lo, st(k, "stage3", 0), "range")
        add("Table 2", f"{p} ({lo}--{hi})", hi, st(k, "stage3", 1), "range")
    for k, p, lo, hi in (("front_el", "0.0033", "0.0020", "0.0050"), ("side_az", "0.0053", "0.0027", "0.0061"),
                         ("front_az", "0.00040", "0.00037", "0.00048")):
        add("Table 2", f"({lo}--{hi})", lo, st(k, "stage1", 0), f"stage2_heads.json summary/{k}/stage1 range")
        add("Table 2", f"({lo}--{hi})", hi, st(k, "stage1", 1), "range")
    for S, f, vals in ((zs, "stage2_heads.json", (("front_az", "54", "52", "59"), ("front_el", "40", "26", "56"), ("side_az", "31", "21", "38"))),
                       (vs, "stage2_heads_verhulst.json", (("front_az", "63", "60", "70"), ("front_el", "40", "29", "60"), ("side_az", "26", "14", "33")))):
        for k, p, lo, hi in vals:
            q = S[k]["rate_and_timing_over_stage1"]
            add("3.2", f"{p}", p, q["median"], f"{f} summary/{k}/rate_and_timing_over_stage1")
            add("3.2", f"{lo}--{hi}", lo, q["range"][0], "range")
            add("3.2", f"{lo}--{hi}", hi, q["range"][1], "range")
    for k, t in (("front_az", r"$3.4\times10^{-4}$"), ("front_el", r"$6.2\times10^{-4}$"), ("side_az", r"$1.0\times10^{-3}$")):
        add("3.2, abstract", t, re.search(r"([\d.]+)\\times10\^\{(-\d)\}", t).group(1),
            zs[k]["rate_and_timing_over_stage1"]["information_ratio_median"] * 10 ** -int(re.search(r"\{(-\d)\}", t).group(1)),
            f"stage2_heads.json summary/{k}/information_ratio_median")
    for k, t in (("front_az", r"$2.5\times10^{-4}$"), ("side_az", r"$1.5\times10^{-3}$")):
        add("4", t, t[1:4], vs[k]["rate_and_timing_over_stage1"]["information_ratio_median"] * 10 ** -int(re.search(r"\{(-\d)\}", t).group(1)),
            f"stage2_heads_verhulst.json summary/{k}/information_ratio_median")
    add("abstract", "about 0.03\\%", "0.03", 100 * zs["front_az"]["rate_and_timing_over_stage1"]["information_ratio_median"], "stage2_heads.json")
    add("abstract", "0.06\\% in elevation", "0.06", 100 * zs["front_el"]["rate_and_timing_over_stage1"]["information_ratio_median"], "stage2_heads.json")
    for S, f, vals in ((zs, "stage2_heads.json", ("1", "10", "21")), (vs, "stage2_heads_verhulst.json", ("2", "12", "23"))):
        for k, p in zip(("front_az", "front_el", "side_az"), vals):
            add("3.2", f"{p}\\%", p, 100 * S[k]["rate_information_share"], f"{f} summary/{k}/rate_information_share")
    add("3.2", "One ear alone keeps 0.2\\%", "0.2", 100 * zs["front_az"]["one_ear_information_share"], "stage2_heads.json one_ear_information_share")
    add("3.2, 4", "16\\% in elevation", "16", 100 * zs["front_el"]["one_ear_information_share"], "stage2_heads.json one_ear_information_share")
    for f, D, vals in (("stage2_heads.json", Z, (("0_1500", "49", "73"), ("1500_3000", "45", "23"), ("3000_6001", "6", "4"))),
                       ("stage2_heads_verhulst.json", V, (("0_1500", "57", "74"),))):
        for band, pa, pe in vals:
            sh = D["timing_shares_front_az_el"][band]
            add("3.2", f"{pa}\\%", pa, 100 * sh[0], f"{f} timing_shares_front_az_el/{band}")
            add("3.2", f"{pe}\\%", pe, 100 * sh[1], f"{f} timing_shares_front_az_el/{band}")
    for f, D, pe in (("stage2_heads.json", Z, "48"), ("stage2_heads_verhulst.json", V, "38")):
        ch = D["checks_front_az_el"]
        add("2.4, 3.2", "by 10\\% in azimuth", "10", 100 * (ch["samehalf"][0] - 1), f"{f} checks/samehalf")
        add("2.4, 3.2", f"{pe}\\% in elevation", pe, 100 * (ch["samehalf"][1] - 1), f"{f} checks/samehalf")
        cov = [100 * (x - 1) for x in ch["cov_h1"] + ch["cov_h2"]]
        add("2.4, 3.2", "1--2\\%", "1", min(cov), f"{f} checks/cov_h1, cov_h2, min")
        add("2.4, 3.2", "1--2\\%", "2", max(cov), "the same, max")
    for k, p in (("ratio_side_front_stage1", "11.4"), ("ratio_vert_horiz_stage1", "7.9"), ("ratio_side_front_rate_and_timing", "6.4"),
                 ("ratio_vert_horiz_rate_and_timing", "5.5"), ("ratio_side_front_rate", "1.35"), ("ratio_vert_horiz_rate", "1.8"),
                 ("ratio_side_front_stage3", "3.3"), ("ratio_vert_horiz_stage3", "3.1")):
        add("3.2, Table 1, 4", p, p, zs[k], f"stage2_heads.json summary/{k}")
    for k, p in (("ratio_side_front_rate_and_timing", "4.1"), ("ratio_vert_horiz_rate_and_timing", "4.9")):
        add("3.2, Table 1, 4", p, p, vs[k], f"stage2_heads_verhulst.json summary/{k}")
    for k, p in (("front_az", "1.17"), ("front_el", "1.02"), ("side_az", "0.75")):
        add("3.2", p, p, vs[k]["rate_and_timing"]["median"] / zs[k]["rate_and_timing"]["median"], "Verhulst median / Zilany median")
    for k, p, lo, hi, e in (("front_az", "65", "64", "72", "2.3"), ("front_el", "37", "32", "48", "7.6"), ("side_az", "40", "31", "67", "7.0")):
        q = zs[k]["stage3_over_rate_and_timing"]
        add("3.3", f"{p}", p, q["median"], f"stage2_heads.json summary/{k}/stage3_over_rate_and_timing")
        add("3.3", f"{lo}--{hi}", lo, q["range"][0], "range")
        add("3.3", f"{lo}--{hi}", hi, q["range"][1], "range")
        add("3.3", f"${e}\\times10^{{-4}}$", e, 1e4 * q["information_ratio_median"], "information_ratio_median")

    # stage 3
    s = js("stage3_sh_summary.json")
    F, X, G = s["all"]["smon_own"]["delta1"], s["all"]["smon_own"]["exact"], s["all"]["smon1.25"]["delta1"]
    s3s = "stage3_sh_summary.json all/smon_own/"
    for v, p, src in ((X["horizontal_az"]["0"], "1.73", "exact/horizontal_az/0"), (X["median_el_front"]["0"], "4.2", "exact/median_el_front/0"),
                      (X["iqr_front"]["az"][0], "1.53", "exact/iqr_front/az"), (X["iqr_front"]["az"][1], "2.01", "exact/iqr_front/az"),
                      (X["iqr_front"]["el"][0], "3.2", "exact/iqr_front/el"), (X["iqr_front"]["el"][1], "5.2", "exact/iqr_front/el"),
                      (X["horizontal_az"]["90"], "6.3", "exact/horizontal_az/90"), (X["front_oblique60"], "2.7", "exact/front_oblique60"),
                      (X["horizontal_az"]["60"], "2.9", "exact/horizontal_az/60"), (X["median_el_front"]["-15"], "3.8", "exact/median_el_front/-15"),
                      (X["median_el_front"]["60"], "9.0", "exact/median_el_front/60"), (X["ratios"]["az45_az0"], "1.59", "exact/ratios/az45_az0"),
                      (X["ratios"]["az90_az0"], "3.5", "exact/ratios/az90_az0"), (X["ratios"]["vertical_horizontal_front"], "2.4", "exact/ratios"),
                      (X["ratios"]["oblique60_horizontal_front"], "1.61", "exact/ratios"),
                      (F["horizontal_az"]["0"], "1.75", "delta1/horizontal_az/0"), (F["median_el_front"]["0"], "4.4", "delta1/median_el_front/0"),
                      (F["median_el_front"]["0"], "4.43", "delta1/median_el_front/0"), (F["horizontal_az"]["90"], "4.99", "delta1/horizontal_az/90"),
                      (F["horizontal_az"]["90"], "5.0", "delta1/horizontal_az/90"), (F["front_oblique60"], "2.6", "delta1/front_oblique60"),
                      (F["iqr_front"]["az"][0], "1.55", "delta1/iqr_front/az"), (F["iqr_front"]["az"][1], "1.99", "delta1/iqr_front/az"),
                      (F["iqr_front"]["el"][0], "3.1", "delta1/iqr_front/el"), (F["iqr_front"]["el"][1], "5.2", "delta1/iqr_front/el"),
                      (F["ratios"]["az45_az0"], "1.60", "delta1/ratios"), (F["ratios"]["az90_az0"], "3.04", "delta1/ratios"),
                      (F["ratios"]["az90_az0"], "3.0", "delta1/ratios"), (F["ratios"]["vertical_horizontal_front"], "2.54", "delta1/ratios"),
                      (F["ratios"]["vertical_horizontal_front"], "2.5", "delta1/ratios"), (F["ratios"]["oblique60_horizontal_front"], "1.63", "delta1/ratios"),
                      (100 * F["shares_spectral_ild_itd"]["0,0,az"][1], "53", "delta1/shares 0,0,az ILD"),
                      (100 * F["shares_spectral_ild_itd"]["0,0,az"][2], "39", "delta1/shares 0,0,az ITD"),
                      (100 * F["shares_spectral_ild_itd"]["0,0,az"][0], "7", "delta1/shares 0,0,az spectral"),
                      (100 * F["shares_spectral_ild_itd"]["0,0,el"][0], "97", "delta1/shares 0,0,el spectral"),
                      (100 * F["shares_spectral_ild_itd"]["90,0,az"][0], "77", "delta1/shares 90,0,az spectral")):
        add("3.3", p, p, v, s3s + src)
    add("3.3, 4", "falls to $1.9^\\circ$", "1.9", G["median_el_front"]["0"], "smon1.25/delta1/median_el_front/0")
    add("3.3", "ratio to 1.2", "1.2", G["ratios"]["vertical_horizontal_front"], "smon1.25/delta1/ratios")
    add("4", "$1.54^\\circ$ with 1.25~dB", "1.54", G["horizontal_az"]["0"], "smon1.25/delta1/horizontal_az/0")
    fv = s["fisher_vs_exact"]
    add("2.5", "median of 0.99", "0.99", fv["ratio_percentiles"]["50"], "stage3_sh_summary.json fisher_vs_exact")
    add("2.5, 3.3", "0.83--1.10", "0.83", fv["ratio_percentiles"]["5"], "fisher_vs_exact 5th percentile")
    add("2.5, 3.3", "0.83--1.10", "1.10", fv["ratio_percentiles"]["95"], "fisher_vs_exact 95th percentile")
    add("2.5", "($n=19\\,584$)", "19584", fv["n"], "fisher_vs_exact n")
    add("2.5", "in 57 cases", "57", fv["n_outside"], "fisher_vs_exact n_outside")
    add("2.5", "(0.3\\%)", "0.3", 100 * fv["n_outside"] / fv["n"], "n_outside / n")
    itd = [c for c in fv["outside"] if c["head"] in (243, 247, 261) and c["el"] < 75]
    add("2.5", "Seventeen of", "17", len(itd), "fisher_vs_exact outside, heads 243, 247, 261, below 75 deg elevation")
    add("2.5", "at seven directions", "7", len({(c["head"], c["az"], c["el"]) for c in itd}), "the same, distinct directions")
    add("2.5", "mostly at $75^\\circ$", "28", sum(c["el"] == 75 for c in fv["outside"] if c not in itd), "outside cases at 75 deg among the other 40 (the paper says mostly)")
    for k, (pm, p99, n) in (("az", ("1.007", "1.15", "24")), ("el", ("1.010", "1.16", "22"))):
        add("3.3", pm, pm, d[f"s3_d1_d05_{k}"][0], "stage3_sh, delta 1 / delta 0.5, median")
        add("3.3", p99, p99, d[f"s3_d1_d05_{k}"][1], "the same, 99th percentile")
        add("3.3", f"in 24 and 22", n, d[f"s3_d1_d05_{k}"][2], "the same, cases beyond 25%")
    for k, (pm, p5, p95) in (("az", ("1.00", "0.84", "1.06")), ("el", ("0.99", "0.80", "1.12"))):
        r = d[f"s3_fisher_exact_{k}"]
        add("3.3", "median of 1.00", pm, r[0], "stage3_sh, Fisher / exact by axis, median")
        add("3.3", f"between {p5} and {p95}", p5, r[1], "5th percentile")
        add("3.3", f"between {p5} and {p95}", p95, r[2], "95th percentile")
    add("3.3", "(median per-head ratio 1.09)", "1.09", d["s3_side_exact_fisher"], "stage3_sh, exact / Fisher at 90 deg")
    fr = d["s3_front_az_range"]
    add("4", "from $1.19^\\circ$ to $5.69^\\circ$", "1.19", fr[0], "stage3_sh, Fisher azimuth threshold in front over heads")
    add("4", "from $1.19^\\circ$ to $5.69^\\circ$", "5.69", fr[1], "the same, max")
    add("4", "$4.08^\\circ$ exact", "4.08", fr[3], "the same, exact, max")
    pars = {k: np.array([float(r[k]) for r in csv.DictReader(open(R / "listener_fits.csv"))])
            for k in ("sigma_spectral", "sigma_prior", "sigma_motor")}
    add("2.5, 2.7", "median 2.62~dB", "2.62", np.median(pars["sigma_spectral"]), "listener_fits.csv sigma_spectral")
    add("2.5", "(range 1.34 to 5.14~dB)", "1.34", pars["sigma_spectral"].min(), "listener_fits.csv sigma_spectral min")
    add("2.5", "(range 1.34 to 5.14~dB)", "5.14", pars["sigma_spectral"].max(), "listener_fits.csv sigma_spectral max")
    add("2.7", "52.1$^\\circ$", "52.1", np.median(pars["sigma_prior"]), "listener_fits.csv sigma_prior")
    add("2.7, 3.5", "12.2", "12.2", np.median(pars["sigma_motor"]), "listener_fits.csv sigma_motor")
    add("2.7", "(up to $33^\\circ$)", "33", pars["sigma_motor"].max(), "listener_fits.csv sigma_motor max")
    p1 = json.loads(str(np.load(R / "observer" / "P0001.npz")["params"]))
    add("Fig. 6", "=1.92$~dB", "1.92", p1["sigma_spectral"], "observer/P0001.npz params")

    # listeners' efficiencies (listener thresholds as in plots/fig_stages.py)
    P, Gt, SH = 0.97 / 1.16, 1.6 / 1.16, 1.5 / 0.771
    Pel, Gel, SH90 = 3.65 / 1.16, 6.5 / 1.16, 1.5 * 4.8 / 0.771
    for v, p in ((P, "0.84"), (Gt, "1.38"), (SH, "1.95"), (Pel, "3.15"), (Gel, "5.6"), (SH90, "9.3"), (SH / P, "2.3")):
        add("3.4, Table 4", p, p, v, "listener thresholds in plots/fig_stages.py")
    a3, e3, s3_ = F["horizontal_az"]["0"], F["median_el_front"]["0"], F["horizontal_az"]["90"]
    a2, e2, s2 = (zs[k]["rate_and_timing"]["median"] for k in ("front_az", "front_el", "side_az"))
    eff = lambda a, b: (a / b) ** 2
    for v, p in ((eff(a3, P), "4.4"), (eff(a3, Gt), "1.6"), (eff(a3, SH), "0.81"), (eff(e3, Pel), "2.0"), (eff(e3, Gel), "0.63"),
                 (eff(s3_, SH90), "0.29")):
        add("3.4, Table 4", p, p, v, "(stage 3 Fisher median / listener)^2")
    for v, p in ((eff(a2, P), "7.7"), (eff(a2, Gt), "2.8"), (eff(a2, SH), "1.4"), (eff(e2, Pel), "15"), (eff(e2, Gel), "4.6"),
                 (eff(s2, SH90), "2.4")):
        add("3.4, Table 4", p, p, 1e4 * v, "1e4 (stage 2 median / listener)^2")
    me = np.median([eff(e2, Pel), eff(e2, Gel)])
    add("3.4", "$9.7\\times10^{-4}$", "9.7", 1e4 * me, "median of the two elevation efficiencies")
    add("3.4", "factor of about 4", "4", me / eff(s2, SH90), "largest / smallest median efficiency")
    add("3.4", "(a factor of five)", "5", eff(a2, P) / eff(a2, SH), "azimuth efficiencies, largest / smallest")
    add("3.4", "2\\% lower in azimuth", "2", 100 * (1 - (X["horizontal_az"]["0"] / a3) ** 2), "exact / Fisher, squared")
    add("3.4", "9\\% lower in elevation", "9", 100 * (1 - (X["median_el_front"]["0"] / e3) ** 2), "exact / Fisher, squared")
    add("3.4", "0.46 at the side", "0.46", eff(X["horizontal_az"]["90"], SH90), "(exact / listener)^2 at 90 deg")

    # localisation observer and pointing: the printed outputs of observer/*.py are not stored; the bounds are
    resp, hcr, azel = bounds()
    add("3.5", "(medians 1.08 and 1.05", "1.08", np.median(hcr[:, 0]), "hcr/ against observer/, median HCR / CRB short axis")
    add("3.5", "(medians 1.08 and 1.05", "1.05", np.median(hcr[:, 1]), "the same, long axis")
    add("3.5", "up to 7 times larger", "7", hcr[:, 0].max(), "the same, short axis, max")
    add("3.5", "(up to 11.5 times", "11.5", np.nanmax(resp), "response variance / J_obs^-1, max over directions")
    side = np.isin(azel[:, 0] % 360, [75, 90, 105, 255, 270, 285])
    m = side & (azel[:, 1] == -20)
    add("3.5", "6 to 11 times at", "6", resp[m, 0].min(), "the same, within 15 deg of the interaural axis, -20 deg")
    add("3.5", "6 to 11 times at", "11", resp[m, 0].max(), "the same, max")
    add("3.5", "1.6 to 2.4 times", "1.6", hcr[m, 0].min(), "HCR / CRB there, min")
    add("3.5", "1.6 to 2.4 times", "2.4", hcr[m, 0].max(), "HCR / CRB there, max")
    more(add)
    return E


def printed(name):
    """Stored printed output of a script (results/printed/<name>.txt), or None."""
    f = R / "printed" / f"{name}.txt"
    if not f.exists():
        return None
    raw = f.read_bytes()
    return raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")


def grab(text, pattern, group=1):
    m = re.search(pattern, text, re.S) if text is not None else None
    return float(m.group(group)) if m else float("nan")


def more(add):
    """Numbers from the metric, the field damping, the ITD check and the stored printed outputs."""
    # metric of the cue stage (results/embedding_*.npz, *_fine.npz)
    from plots.fig_metric import CENTRES, load
    from plots.geodesic_circles import Metric
    from scipy.integrate import simpson
    from scipy.interpolate import RegularGridInterpolator
    band = None
    for kind, (h, fr, m90, area, discs) in (("cues", ("140", "39", "33", "2776", "880")),
                                            ("cues125", ("178", "77", "47", "6289", "2000"))):
        z = np.load(R / f"embedding_{kind}.npz")
        a, e, J = np.radians(z["az"]), np.radians(z["el"]), z["J"]
        i0 = int(np.argmin(np.abs(z["el"])))
        mer = lambda az0: np.trapezoid(np.sqrt(J[int(np.argmin(np.abs(((z["az"] - az0 + 180) % 360) - 180))), :, 1, 1]), e)
        A = simpson(np.sqrt(np.linalg.det(J)).sum(0) * np.cos(e) * np.diff(a).mean(), x=e)
        band = 2 * np.pi * (np.sin(e[-1]) - np.sin(e[0]))
        src = f"embedding_{kind}.npz J"
        add("3.3", f"{h}~$d'$" if kind == "cues" else f"({h}~$d'$)", h, np.sqrt(J[:, i0, 0, 0]).sum() * np.diff(a).mean(), src + ", horizontal plane")
        add("3.3", f"{fr}~$d'$", fr, mer(0) + mer(180), src + ", front and rear meridians")
        add("3.3", f"{m90}~$d'$", m90, mer(90), src + ", meridian through 90 deg")
        add("3.3", f"{area}~$d'^2$", area, A, src + ", area (Simpson in elevation)")
        if kind == "cues125":
            add("3.3", "lengthens by\n27\\%", "27", 100 * (np.sqrt(J[:, i0, 0, 0]).sum() * np.diff(a).mean() / hor0 - 1), "horizontal plane, 1.25 dB against fitted")
            add("3.3", "grows by 42\\%", "42", 100 * (mer(90) / m900 - 1), "90 deg meridian, 1.25 dB against fitted")
        else:
            hor0, m900 = np.sqrt(J[:, i0, 0, 0]).sum() * np.diff(a).mean(), mer(90)
        add("3.3", f"about {discs}", discs, round(A / np.pi, -1 if kind == "cues" else -2), "area / pi, to two significant figures")
        if kind == "cues":
            add("3.3", "radius $3.3^\\circ$", "3.3", np.degrees(np.sqrt(band / (A / np.pi) / np.pi)), "solid angle per disc")
        az, el, X, Jf = load(kind)
        f = RegularGridInterpolator((np.r_[az, az[0] + 360], el), np.concatenate([X, X[:1]], 0))
        met, r = Metric(az, el, Jf), []
        for a0, e0 in CENTRES:
            p, _ = met.circle(a0, e0)
            q = np.c_[(p[:, 0] + 180) % 360 - 180, p[:, 1]]
            q[:, 0] = np.where(q[:, 0] < az[0], q[:, 0] + 360, q[:, 0])
            c = np.array([[a0 if a0 >= az[0] else a0 + 360, e0]], float)
            dd = np.linalg.norm(f(q) - f(c)[0], axis=1)
            r += [dd.min(), dd.max()]
        add("Fig. 7", "lie 0.93 to 1.05", "0.93", min(r), f"embedding_{kind}_fine.npz, drawn geodesic circles, min distance")
        add("Fig. 7", "lie 0.93 to 1.05", "1.05", max(r), "the same, max")

    # resolution of the damped field fit (measured directions and cap points of dirinfo.shfield)
    from dirinfo.shfield import degrees_of, fibonacci, sh_real
    rm = np.load(R / "field_cv_ring.npz")["r"]
    cap = fibonacci(3000)
    cap = cap[cap[:, 2] < rm[:, 2].min() - np.sin(np.radians(2.5))]
    Y = sh_real(35, np.vstack([rm, cap]))
    deg = degrees_of(35)
    G = Y.T @ Y
    dg = np.diag(np.linalg.solve(G + 1e-3 * np.diag((1 + deg * (deg + 1.0)) ** 2), G))
    g = np.array([dg[deg == n].mean() for n in range(36)])
    add("2.2", "near degree 15", "15", np.interp(-0.5, -g, np.arange(36)), "resolution of the fit, degree where the gain is 0.5")
    add("2.2", "near degree 12)", "12", np.interp(-np.sqrt(0.5), -g, np.arange(36)), "degree where the power gain is 0.5")

    itd = json.loads((R / "itd_interpolation.json").read_text())
    add("2.5", "median of 0.09~JND", "0.09", itd["median_jnd"], "itd_interpolation.json")
    add("2.5", "(20.8~\\textmu s)", "20.8", itd["sample_us"], "itd_interpolation.json, one sample")

    # pooled predictions at lateral targets (results/pointing.npy)
    from observer.pointing_summary import load as pload, pooled
    ratios = []
    for p in pooled(pload(R / "pointing.npy")[0]).values():
        M, Pp = p["cc"] / p["n"], p["observer"] / p["n"]
        w, V = np.linalg.eigh(Pp)
        _, Vm = np.linalg.eigh(M)
        if np.degrees(np.arccos(min(1.0, abs(V[:, 1] @ Vm[:, 1])))) > 45:
            ratios.append(np.sqrt(w[1] / w[0]))
    add("3.6", "(axis ratio 1.2 to 1.4)", "1.2", min(ratios), "pointing.npy, pooled observer prediction, axis ratio at targets beyond 45 deg")
    add("3.6", "(axis ratio 1.2 to 1.4)", "1.4", max(ratios), "the same, max")

    # observer table: MAP block of observer.observer_table, motor columns of observer.motor_scatter
    t, ms = printed("observer.observer_table"), printed("observer.motor_scatter")
    rows = (("all directions", "all ", "all"), (r"front, $|\phi|\le30^\circ$, $\vartheta=0$", "front ", "front"),
            (r"side, $60^\circ$--$120^\circ$, $\vartheta=0$", "side ", "side"),
            (r"rear, $|\phi|\ge150^\circ$, $\vartheta=0$", "rear ", "rear"),
            (r"$\vartheta=-20^\circ$", "el -20 ", "el -20"), (r"$\vartheta=20^\circ$", "el 20 ", "el 20"),
            (r"$\vartheta=45^\circ$", "el 45 ", "el 45"))
    tex_rows = {}
    for label, key, mkey in rows:
        line = re.search(r"\n" + re.escape(key) + r"[^\n]*", t.split("\nML")[0]).group(0) if t else ""
        v = [float(x) for x in re.findall(r"-?\d+\.\d+", line)]
        mm = re.search(r"\n" + re.escape(mkey) + r"\s+n\s+\d+\s+with motor min/max ([\d.]+) / ([\d.]+)", "\n" + (ms or ""))
        motor = (float(mm.group(1)), float(mm.group(2))) if mm else (np.nan, np.nan)
        tex_rows[label] = (v, motor)
    for label, (v, motor) in tex_rows.items():
        if len(v) < 14:
            v = [np.nan] * 14
        cells = (("az", v[0]), ("el", v[1]), ("min", v[2]), ("max", v[3]), ("below", 100 * v[4]), ("AJA", v[5]),
                 ("AJA below", 100 * v[6]), ("A_el", v[8]), ("motor min", motor[0]), ("motor max", motor[1]),
                 ("local", v[-1]))
        E_row = label
        for name, val in cells:
            add("Table 4", f"{E_row} | {name}", None, val, f"printed/observer.observer_table (MAP) and observer.motor_scatter, {name}")

    b = printed("observer.bootstrap")
    add("3.5", "At 34\\% of directions", "34", 100 * grab(b, r"entirely below 1: ([\d.]+)"), "printed/observer.bootstrap")
    for reg, p in (("rear", "48"), ("side", "41"), ("el 45", "39")):
        add("3.5", f"({p}\\%", p, 100 * grab(b, re.escape(reg) + r"\s+interval below 1: ([\d.]+)"), f"printed/observer.bootstrap, {reg}")
    add("3.5", "without the prior 32\\%", "32", 100 * grab(t, r"\nML.*?\nall\s+\d+ \|[^|]*\|\s+[\d.]+ /\s+[\d.]+\s+([\d.]+)"), "printed/observer.observer_table, ML, all")
    add("3.5", "by 0.74 in elevation", "0.74", grab(t, r"\nML.*?\nall\s+\d+ \|[^|]*\|[^|]*\|[^|]*\|\s+[\d.]+\s+([\d.]+)"), "printed/observer.observer_table, ML, all, A el")
    add("3.5", "(median 3.0 and 3.1)", "3.0", grab(t, r"\nall\s+\d+ \|(?:[^|]*\|){5}\s+([\d.]+) /"), "printed/observer.observer_table, MAP, axis ratio C")
    add("3.5", "(median 3.0 and 3.1)", "3.1", grab(t, r"\nall\s+\d+ \|(?:[^|]*\|){5}\s+[\d.]+ /\s+([\d.]+)"), "the same, J^-1")
    for key, p in (("all ", "7"), ("front ", "3"), ("side ", "15")):
        add("3.5", f"{p}^\\circ$", p, grab(t, r"\n" + re.escape(key) + r"[^\n]*?/\s+[\d.]+\s+(\d+) \|\s+[\d.]+\n"), f"printed/observer.observer_table, MAP, angle, {key.strip()}")
    for lo, p in (("0.00", "51"),):
        add("3.5", "fewer than half are local, 51\\% do", p, 100 * grab(t, r"local " + lo + r"-0.50:.*?below 1 ([\d.]+)"), "printed/observer.observer_table, local bins")
    lb = [grab(t, r"local " + lo + r".*?below 1 ([\d.]+)") for lo in ("0.70", "0.85", "0.95")]
    add("3.5", "1 to 3\\% of directions", "1", 100 * min(lb), "printed/observer.observer_table, local bins at least 0.70")
    add("3.5", "1 to 3\\% of directions", "3", 100 * max(lb), "the same, max")
    ns = printed("observer.noise_scale")
    for k, col in (("observer patch", "1"), ("observer_noise0.5", "0.5"), ("observer_noise0.25", "0.25"),
                   ("observer_noise0.1", "0.1"), ("observer_noise0.03", "0.03")):
        blk = re.search(re.escape(k) + r"[^\n]*templates[^\n]*\n\s+ml:([^\n]*)", ns or "")
        line = blk.group(1) if blk else ""
        for name, pat in (("az", r"var ratio az ([\d.]+)"), ("el", r"var ratio az [\d.]+ el ([\d.]+)"), ("A_el", r"A az [\d.]+ el ([\d.]+)")):
            add("Table 5", f"noise {col} | {name}", None, grab(line, pat), f"printed/observer.noise_scale, {k}, ML")
    add("2.7", "1.23 against 1.19", "1.23", grab(ns, r"observer_global_only[^\n]*\n[^\n]*\n\s+map: C/J\^-1 min eig median ([\d.]+)"), "printed/observer.noise_scale, global only, MAP")
    add("2.7", "1.23 against 1.19", "1.19", grab(ns, r"observer patch[^\n]*\n[^\n]*\n\s+map: C/J\^-1 min eig median ([\d.]+)"), "printed/observer.noise_scale, observer, MAP")
    cc = printed("observer.core_covariance")
    add("3.5", "of 0.25 times", "0.25", grab(cc, r"\nfront\s+full [\d.]+ / [\d.]+\s+core [\d.]+ / ([\d.]+)"), "printed/observer.core_covariance, front, longer axis")
    add("3.5", "(median 0.41 over all directions)", "0.41", grab(cc, r"core \(MCD, 75%\) narrow [\d.]+ wide ([\d.]+)"), "printed/observer.core_covariance, all, longer axis")

    ps, pl, pt = printed("observer.pointing_summary"), printed("observer.pointing_summary_local30"), printed("observer.pointing_targets")
    J_ = lambda s: json.loads(s[s.index("{"):s.rindex("}") + 1]) if s else {}
    s45, s30 = J_(ps), J_(pl)
    if s45:
        for k, p in (("responses", "5742"), ("local", "4345"), ("contrasts", "3124")):
            add("3.6", p, p, s45[k], f"printed/observer.pointing_summary, {k}")
        for m_, (c, lo, hi, r, rlo, rhi) in (("observer", ("-0.01", "-0.04", "0.01", "0.83", "0.70", "0.97")),
                                              ("bound", ("-0.04", "-0.09", "0.00", "1.05", "0.91", "1.20"))):
            for p, v in ((c, s45[m_]["corr"]), (lo, s45[m_]["corr_ci"][0]), (hi, s45[m_]["corr_ci"][1]), (r, s45[m_]["major_over_minor"]),
                         (rlo, s45[m_]["major_over_minor_ci"][0]), (rhi, s45[m_]["major_over_minor_ci"][1])):
                add("3.6", p, p, v, f"printed/observer.pointing_summary, {m_}")
        for k, p, n in (("dloglik_observer_vs_isotropic", "326", "26"), ("dloglik_bound_vs_isotropic", "158", "23"), ("dloglik_observer_vs_bound", "168", "23")):
            add("3.6", f"by {p}" if k != "dloglik_bound_vs_isotropic" else f"and {p}", p, s45[k]["total"], f"printed/observer.pointing_summary, {k}")
            add("3.6", f"{n}", n, s45[k]["listeners_better"], "listeners better")
        add("2.7", "At 6 targets", "6", s45["removed_targets"], "printed/observer.pointing_summary, removed targets")
    if s30:
        add("3.6", "(2311 contrasts", "2311", s30["contrasts"], "printed/observer.pointing_summary_local30")
        add("3.6", "after 3 at targets", "3", s30["removed_contrasts"], "the same, removed contrasts")
        for p, v in (("0.01", s30["observer"]["corr"]), ("-0.01", s30["bound"]["corr"]), ("0.85", s30["observer"]["major_over_minor"]),
                     ("0.72", s30["observer"]["major_over_minor_ci"][0]), ("1.00", s30["observer"]["major_over_minor_ci"][1]),
                     ("0.87", s30["bound"]["major_over_minor"]), ("0.71", s30["bound"]["major_over_minor_ci"][0]),
                     ("1.09", s30["bound"]["major_over_minor_ci"][1]), ("5", -s30["dloglik_observer_vs_bound"]["total"])):
            add("3.6", p, p, v, "printed/observer.pointing_summary_local30")
    add("3.6", "(51 to 136", "51", grab(pt, r"contrasts per target (\d+)-"), "printed/observer.pointing_targets")
    add("3.6", "(51 to 136", "136", grab(pt, r"contrasts per target \d+-(\d+)"), "the same")
    add("3.6", "median $28^\\circ$", "28", grab(pt, r"observer: median angle ([\d.]+)"), "printed/observer.pointing_targets, observer")
    add("3.6", "within $8^\\circ$", "8", grab(pt, r"observer: [^\n]*?median plane max ([\d.]+)"), "the same, median plane max")
    add("3.6", "more than $45^\\circ$ from it at\n8 targets", "8", grab(pt, r"observer: [^\n]*?>45 at (\d+)"), "the same, beyond 45 deg")
    add("3.6", "below 1 at 20 of the 32 targets", "20", grab(pt, r"observer: [^\n]*?ratio < 1 at (\d+)"), "the same")
    add("3.6", "(median 0.85)", "0.85", grab(pt, r"observer: [^\n]*?median ([\d.]+)\n"), "the same")
    add("3.6", "median angle is $24^\\circ$", "24", grab(pt, r"bound: median angle ([\d.]+)"), "printed/observer.pointing_targets, bound")
    add("3.6", "with 10\ntargets", "10", grab(pt, r"bound: [^\n]*?>45 at (\d+)"), "the same")
    q = printed("observer.quadrant_errors")
    for p, pat in (("15.6", r"observer off-plane ([\d.]+)%"), ("15.3", r"listeners ([\d.]+)%"), ("13.9", r"observer ([\d.]+)%, listeners"),
                   ("14.1", r"ten horizontal: observer [\d.]+%, listeners ([\d.]+)%"), ("0.52", r"directions ([\d.]+) \("), ("0.13", r"directions [\d.]+ \(p ([\d.]+)\)"),
                   ("0.57", r"listeners ([\d.]+) \(p")):
        add("3.3", p, p, grab(q, pat), "printed/observer.quadrant_errors")
    od = {int(k): float(v) for k, v in re.findall(r"(\d+): np.float64\(([\d.]+)\)", (q or "").split("per direction listeners")[0])}
    ld = {int(k): float(v) for k, v in re.findall(r"(\d+): np.float64\(([\d.]+)\)", (q or "").split("per direction listeners")[-1])} if q else {}
    if od and ld:
        for a in (120, 180, 240):
            add("3.3", "(21\\%, against", "21", od[a], f"printed/observer.quadrant_errors, observer at {a} deg")
        add("3.3", "10 to 16\\% for listeners", "10", min(ld[a] for a in (120, 180, 240)), "listeners there, min")
        add("3.3", "10 to 16\\% for listeners", "16", max(ld[a] for a in (120, 180, 240)), "listeners there, max")
        add("3.3", "(41\\%", "41", ld[60], "listeners at 60 deg")
        add("3.3", "19\\%)", "19", od[60], "observer at 60 deg")

    # checks of the field (need the SONICOM HRTFs) and of the nerve stage (needs the AMT)
    pc = printed("checks.phasor_cancellation")
    for rng, p in (("5000- 8000", "11"), ("8000-12000", "24"), ("12000-16000", "34"), ("1500- 3000", "0.3")):
        add("2.2", f"{p}\\%", p, 100 * grab(pc, re.escape(rng) + r" Hz\s+fraction \|u\| < 0.5: ([\d.]+)"), f"printed/checks.phasor_cancellation, {rng} Hz")
    ex = printed("checks.excess_phase")
    vals = [float(x) for x in re.findall(r"(?:azimuth|elevation) (?:median )?([\d.]+) \[", ex or "")]
    add("2.2", "0.47 to 1.45", "0.47", min(vals) if vals else np.nan, "printed/checks.excess_phase, medians over heads, min")
    add("2.2", "0.47 to 1.45", "1.45", max(vals) if vals else np.nan, "the same, max")
    ls = R / "level_step_zilany.json"
    lv = json.loads(ls.read_text()) if ls.exists() else {}
    st = lv.get("step_01_1", {})
    add("2.4", "differ by 9\\%", "9", 100 * st.get("spectra", {}).get("rel", np.nan), "level_step_zilany.json step_01_1 spectra rel")
    add("2.4", "those of the counts by 0.5\\%", "0.5", 100 * st.get("counts", {}).get("rel", np.nan), "level_step_zilany.json step_01_1 counts rel")
    from stages.nerve import U as UN, rate_code, schur, threshold
    from stages.stage2_filters import HEADS
    rise = []
    for sid in HEADS:
        for k, axes in ((1, ("az", "el")), (7, ("az",))):
            z = io.loadmat(R / "stage2_sh" / "spectra_nder40" / f"{sid:04d}_{k:02d}.mat")
            J = rate_code(z, "both") + z["Jx_both_all"].sum(0)
            rise += [100 * (threshold(schur(J), UN[a]) / threshold(J[:2, :2], UN[a]) - 1) for a in axes]
    add("2.4", "a median of 0.2\\%", "0.2", np.median(rise), "spectra_nder40, threshold with level removed / with level known")
    add("2.4", "at most 2.4\\%", "2.4", max(rise), "the same, max")

    pars = {"sigma_motor": np.array([float(r["sigma_motor"]) for r in csv.DictReader(open(R / "listener_fits.csv"))])}
    zs, vs = js("stage2_heads.json")["summary"], js("stage2_heads_verhulst.json")["summary"]

    # 120 against 40 derivative tokens (results/stage2_sh/spectra_nder120/)
    ch, sh40, sh120 = [], [], []
    for sid in (1, 15):
        res_ = {}
        for src in ("spectra_nder40", "spectra_nder120"):
            z = io.loadmat(R / "stage2_sh" / src / f"{sid:04d}_01.mat")
            J = schur(rate_code(z, "both") + z["Jx_both_all"].sum(0))
            tot = np.diag(z["Jx_both_all"].sum(0))[:2]
            same = np.diag((z["J1_both_all"] + z["J2_both_all"]).sum(0))[:2] / 2
            res_[src] = (np.array([threshold(J, UN[a_]) for a_ in ("az", "el")]), 100 * (same / tot - 1))
        ch.append(100 * np.abs(res_["spectra_nder120"][0] / res_["spectra_nder40"][0] - 1))
        sh40.append(res_["spectra_nder40"][1]); sh120.append(res_["spectra_nder120"][1])
    ch, sh40, sh120 = np.array(ch), np.array(sh40), np.array(sh120)
    add("2.4", "by at most\n0.4\\% in azimuth", "0.4", ch[:, 0].max(), "spectra_nder120 against spectra_nder40, P0001 and P0015, front")
    add("2.4", "and 0.5\\% in elevation, while", "0.5", ch[:, 1].max(), "the same, elevation")
    add("2.4", "falls from 10\\% to 3\\% in azimuth", "10", sh40[:, 0].max(), "same-half excess, 40 tokens, azimuth, max over the two heads")
    add("2.4", "falls from 10\\% to 3\\% in azimuth", "3", sh120[:, 0].max(), "the same, 120 tokens")
    add("2.4", "40--53\\% to 13--17\\%", "40", sh40[:, 1].min(), "same-half excess, 40 tokens, elevation, min")
    add("2.4", "40--53\\% to 13--17\\%", "53", sh40[:, 1].max(), "the same, max")
    add("2.4", "40--53\\% to 13--17\\%", "13", sh120[:, 1].min(), "the same, 120 tokens, min")
    add("2.4", "40--53\\% to 13--17\\%", "17", sh120[:, 1].max(), "the same, 120 tokens, max")
    from scipy.stats import norm
    add("2.5", "about 18.5~\\textmu s", "18.5", 0.569 * 32.5, "sigma_ITD x tau_0")
    add("2.6", "divided by 1.16", "1.16", np.sqrt(2) * norm.ppf(0.794), "sqrt(2) z(0.794)")
    add("2.6", "divided by 0.77", "0.77", np.sqrt(2) * norm.ppf(0.707), "sqrt(2) z(0.707)")
    add("3.3", "$p<0.001$", "0.001", 0.001 if grab(printed("observer.quadrant_errors"), r"listeners [\d.]+ \(p ([\de.+-]+)\)") < 0.001 else np.nan, "printed/observer.quadrant_errors, p below 0.001")

    # observer cue field in front (results/exact_contours/)
    eq, ee, ar = [], [], []
    for f in sorted((R / "exact_contours").glob("P*.npz")):
        z = np.load(f)
        azel, ang = z["azel"], np.degrees(z["ang"])
        front = (azel[:, 1] == 0) & (np.abs(((azel[:, 0] + 180) % 360) - 180) <= 30)
        ia = [int(np.argmin(np.abs(ang - x))) for x in (0, 180)]
        ie = [int(np.argmin(np.abs(ang - x))) for x in (90, 270)]
        for i in np.where(front)[0]:
            eq.append(np.mean(z["quad"][i, ie])); ee.append(np.mean(z["exact"][i, ie]))
            ar.append(np.mean(z["exact"][i, ia]) / np.mean(z["quad"][i, ia]))
    add("3.3", "is $7.2^\\circ$ from", "7.2", np.median(eq), "exact_contours, elevation in front, from J_obs")
    add("3.3", "$4.3^\\circ$ from the exact contour", "4.3", np.median(ee), "exact_contours, elevation in front, exact")
    add("3.3", "(median ratio 1.00)", "1.00", np.median(ar), "exact_contours, azimuth in front, exact / J_obs")

    # motor scatter after the selection of local responses (listener_fits.csv, dirinfo.observer)
    from dirinfo import observer as ob
    from dirinfo.pge import sigma_to_kappa
    rng = np.random.default_rng(1)
    t0 = ob.unit(np.array([0.0]), np.array([0.0]))[0]
    u1, u2 = ob.basis(t0)
    over = []
    for sm in pars["sigma_motor"]:
        pp = ob.vmf_perturb(np.repeat(t0[None], 400000, 0), sigma_to_kappa(sm), rng)
        x = ob.log_map(t0, u1, u2, pp[ob.local_mask(pp, t0, ob.LOCAL)])
        over.append(sm ** 2 / np.var(x, 0).mean())
    add("2.7", "by up to a factor of 2.7", "2.7", max(over), "sigma_motor^2 / per-axis variance of the local vMF samples, front target, max over listeners")

    # pointing data (LOCALISATION_CSV, results/pointing.npy)
    if paths.LOCALISATION_CSV.exists():
        import pandas as pd
        dd = pd.read_csv(paths.LOCALISATION_CSV)
        mm = dd[dd.condition == "Measured"]
        per_t = mm.groupby(["participant", "azi_target", "ele_target"]).size()
        nt = mm.groupby("participant")[["azi_target", "ele_target"]].apply(lambda x: len(x.drop_duplicates()))
        for p_, v in (("33", nt.min()), ("45", nt.max())):
            add("2.7", "heard 33 to 45", p_, v, "LOCALISATION_CSV, targets per listener (Measured)")
        for p_, v in (("3", per_t.min()), ("9", per_t.max()), ("3", per_t.median())):
            add("2.7", "giving 3 to 9 responses per target (median 3)", p_, v, "LOCALISATION_CSV, responses per target")
    else:
        for p_ in ("33", "45", "3", "9", "3"):
            add("2.7", "heard 33 to 45", p_, np.nan, "LOCALISATION_CSV not found")
    from observer.pointing_summary import MIN_LOCAL, REPS
    low = [(r["sid"], r["targets"][i][1]) for r in np.load(R / "pointing.npy", allow_pickle=True)
           for i in range(len(r["targets"])) if r["frac_sim_motor"][i] * REPS < MIN_LOCAL]
    add("2.7", "At 6 targets of 6 listeners", "6", len({s_ for s_, _ in low}), "pointing.npy, listeners with a target below MIN_LOCAL")
    add("2.7", "all at $90^\\circ$ elevation", "90", min(e_ for _, e_ in low), "the same, lowest elevation of those targets")

    # the two nerve models and the loss factors
    rz = [vs[k]["rate_and_timing"]["median"] / zs[k]["rate_and_timing"]["median"] for k in ("front_az", "front_el", "side_az")]
    add("abstract", "within 25\\% of these", "25", 100 * max(abs(x - 1) for x in rz), "Verhulst / Zilany medians, largest departure from 1")
    add("4, 5", "0.75 to 1.17 times", "0.75", min(rz), "Verhulst / Zilany medians, min")
    add("4, 5", "0.75 to 1.17 times", "1.17", max(rz), "the same, max")
    sig1 = lambda x: float(f"{x:.1g}")
    ez = [zs[k]["rate_and_timing_over_stage1"]["information_ratio_median"] for k in ("front_az", "front_el", "side_az")]
    ev = [vs[k]["rate_and_timing_over_stage1"]["information_ratio_median"] for k in ("front_az", "front_el", "side_az")]
    add("4", "a factor of 1000 to 3000", "1000", sig1(1 / max(ez)), "1 / largest Zilany efficiency, one significant figure")
    add("4", "a factor of 1000 to 3000", "3000", sig1(1 / min(ez)), "1 / smallest Zilany efficiency")
    add("4", "or 700 to 4000", "700", sig1(1 / max(ev)), "1 / largest Verhulst efficiency")
    add("4", "or 700 to 4000", "4000", sig1(1 / min(ev)), "1 / smallest Verhulst efficiency")


def table_rows(tex):
    """Printed values of the stage-2 table rows, keyed as the entries."""
    out = {}
    block = tex[tex.index(r"\label{tab:stage2}"):tex.index(r"\end{tabular}", tex.index(r"\label{tab:stage2}"))]
    model = None
    names = {"Rate and timing": "rate_and_timing", "Timing": "timing", "Rate": "rate", "One ear": "one_ear"}
    for line in block.splitlines():
        if "zilany2014" in line:
            model = "Zilany"
        elif "verhulst2018" in line:
            model = "Verhulst"
        mm = re.match(r"\\quad (.+?) & (.+)\\\\", line.strip())
        if mm and model:
            cells = [c.strip() for c in mm.group(2).split("&")]
            for key, cell in zip(("front_az", "front_el", "side_az"), cells):
                v = re.match(r"([\d.]+) \(([\d.]+)--([\d.]+)\)", cell)
                code = names[mm.group(1)]
                out[f"{model} {code} {key}"], out[f"{model} {code} {key} lo"], out[f"{model} {code} {key} hi"] = v.groups()
    block = tex[tex.index(r"\label{tab:observer}"):tex.index(r"\end{tabular}", tex.index(r"\label{tab:observer}"))]
    for line in block.splitlines():
        c = [x.strip() for x in line.strip().rstrip("\\").split("&")]
        if len(c) == 9 and re.match(r"[\d.]+$", c[1]):
            mn, mx = c[3].split("/")
            aja = re.match(r"([\d.]+) \(([\d.]+)\\%\)", c[5]).groups()
            mo = c[7].split("/")
            for name, v in (("az", c[1]), ("el", c[2]), ("min", mn), ("max", mx), ("below", c[4].replace("\\%", "")),
                            ("AJA", aja[0]), ("AJA below", aja[1]), ("A_el", c[6]), ("motor min", mo[0]),
                            ("motor max", mo[1]), ("local", c[8])):
                out[f"{c[0]} | {name}"] = v.strip()
    block = tex[tex.index(r"\label{tab:noise}"):tex.index(r"\end{tabular}", tex.index(r"\label{tab:noise}"))]
    for line in block.splitlines():
        c = [x.strip() for x in line.strip().rstrip("\\").split("&")]
        name = "az" if "azimuth" in c[0] else "el" if "elevation" in c[0] else "A_el" if "A_{" in c[0] else None
        if name and len(c) == 6:
            for col, v in zip(("1", "0.5", "0.25", "0.1", "0.03"), c[1:]):
                out[f"noise {col} | {name}"] = v
    return out


def rounds_to(value, printed):
    if not np.isfinite(value):
        return False
    q = Decimal(printed)
    return Decimal(repr(value)).quantize(q, rounding=ROUND_HALF_UP) == q


def main(tex_path, out):
    tex = re.sub(r"\s+", " ", open(tex_path).read())
    table = table_rows(open(tex_path).read())
    rows, fails = [], []
    for loc, text, printed, value, src in entries():
        if printed is None:
            printed, found = table[text], True
        else:
            found = re.sub(r"\s+", " ", text) in tex
        ok = found and rounds_to(value, printed)
        rows.append({"location": loc, "text": text, "printed": printed, "stored": f"{value:.6g}", "source": src,
                     "in_paper": found, "rounds_to_printed": ok})
        if not ok:
            fails.append(rows[-1])
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} numbers, {len(fails)} fail")
    for r in fails:
        print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tex")
    ap.add_argument("--out", default=str(R / "paper_numbers.csv"))
    a = ap.parse_args()
    main(a.tex, a.out)
