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
    return E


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
    return out


def rounds_to(value, printed):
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
