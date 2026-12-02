"""Stage 1 over the sphere and by frequency.

Sphere: median over heads of the azimuth and elevation thresholds at d' = 1 on the 15-deg grid (azimuth -180 to
165 deg, elevation -30 to 75 deg), level and band gains roved (sigma = 10 dB), delta = 1 deg (5 deg on the barycentric
field), nominal noise floor.
Frequency: information per 1-ERB band with the source spectrum known (same delta, nominal noise floor) for
both ears and for the sum of the two ears alone, as a share of the both-ears total, at the front and at 30 deg
elevation; and the share above 1.5 kHz. Medians over heads.
Usage: python -m stages.stage1_maps
Output: results/stage1_sh_maps.json, figures/stage1_sphere.pdf, figures/stage1_bands.pdf
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402

from dirinfo import field, hrtf, paths  # noqa: E402

STAGE = field.results_dir("stage1")
TAG = STAGE.name
INK, INK2, GRID = "#1f1f1e", "#5e5d59", "#e4e3df"
BOTH, MONO = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.serif": ["LM Roman 10"], "mathtext.fontset": "cm",
                     "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def thresholds(J):
    """Azimuth and elevation thresholds (deg) from Fisher matrices (..., 2, 2)."""
    return np.degrees(J[..., 0, 0] ** -0.5), np.degrees(J[..., 1, 1] ** -0.5)


def main():
    files = [STAGE / f"{s:04d}.npz" for s in hrtf.LISTENERS_34]
    z0 = np.load(files[0])
    az, el = z0["az"], z0["el"]
    versions, deltas, noise = list(z0["versions"]), list(z0["deltas"]), list(z0["noise_db"])
    v, d, n = versions.index("spectrum10"), deltas.index(1.0 if field.KIND == "sh" else 5.0), noise.index(0.0)
    J = np.stack([np.load(f)["J"][:, d, n, v, 0] for f in files])           # (heads, dirs, 2, 2)
    Jb = np.stack([np.load(f)["Jband"] for f in files])                      # (heads, dirs, bands, ears, 2, 2)
    flo = z0["band_lo_hz"]
    taz, tel = thresholds(J)
    maz, mel = np.median(taz, 0), np.median(tel, 0)
    AZ, EL = np.unique(az), np.unique(el)
    grid = lambda m: np.array([[m[(az == a) & (el == e)][0] for a in AZ] for e in EL])
    out = {"heads": len(files), "azimuth_deg": AZ.tolist(), "elevation_deg": EL.tolist(),
           "azimuth_threshold_deg": np.round(grid(maz), 6).tolist(),
           "elevation_threshold_deg": np.round(grid(mel), 6).tolist(), "bands": {}}

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw=dict(wspace=0.6))
    for ax, m, name in ((axes[0], grid(maz), "azimuth"), (axes[1], grid(mel), "elevation")):
        edges_a = np.concatenate([AZ - 7.5, [AZ[-1] + 7.5]])
        edges_e = np.concatenate([EL - 7.5, [EL[-1] + 7.5]])
        pc = ax.pcolormesh(edges_a, edges_e, m, cmap="Blues", norm=LogNorm(m.min(), m.max()), shading="flat")
        cb = fig.colorbar(pc, ax=ax, fraction=0.05, pad=0.02)
        cb.set_label(f"{name} threshold (deg)")
        cb.outline.set_edgecolor(INK2)
        ax.set_xlabel("azimuth (deg), positive to the left")
        ax.set_ylabel("elevation (deg)")
        ax.set_xticks(range(-180, 181, 90))
        ax.set_yticks(range(-30, 76, 30))
        ax.set_title(f"({'ab'[name == 'elevation']}) {name} threshold, ear signals", fontsize=8, color=INK, loc="left")
    fig.savefig(paths.figure("stage1_sphere.pdf"), bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True, gridspec_kw=dict(wspace=0.1))
    for key, (a0, e0) in (("front", (0.0, 0.0)), ("elevation_30", (0.0, 30.0))):
        k = int(np.where((az == a0) & (el == e0))[0][0])
        both = Jb[:, k, :, 0]                                                # (heads, bands, 2, 2)
        mono = Jb[:, k, :, 1] + Jb[:, k, :, 2]
        tot = both.sum(1)
        res = {}
        for i, ax_name in enumerate(("azimuth", "elevation")):
            sb = np.median(both[..., i, i] / tot[:, None, i, i], 0)
            sm = np.median(mono[..., i, i] / tot[:, None, i, i], 0)
            above = np.median(both[:, flo >= 1500][..., i, i].sum(1) / tot[:, i, i])
            res[ax_name] = {"share_both_ears": np.round(sb, 6).tolist(),
                            "share_each_ear_summed": np.round(sm, 8).tolist(),
                            "share_above_1500hz": round(float(above), 4)}
            if key == "front":
                ax = axes[i]
                ax.plot(flo, sb, color=BOTH, lw=2, marker="o", ms=3, label="both ears")
                ax.plot(flo, sm, color=MONO, lw=2, marker="o", ms=3, label="each ear alone, summed")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel("lower edge of the 1-ERB band (Hz)")
                ax.grid(True, color=GRID, lw=0.5)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                ax.set_title(f"({'ab'[i]}) {ax_name}, front", fontsize=8, color=INK, loc="left")
        out["bands"][key] = res
    axes[0].set_ylabel("share of the information")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.06))
    out["band_lo_hz"] = flo.tolist()
    fig.savefig(paths.figure("stage1_bands.pdf"), bbox_inches="tight")
    paths.results(f"{TAG}_maps.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
