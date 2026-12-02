"""The geometry of the cue-stage metric: (a) the direction sphere with geodesic circles of radius 1 d'; (b, c) the
same sphere embedded with distance measured in d' (plots/embedding_refine.py), for each listener's fitted spectral
noise and for 1.25 dB, at a common scale. Line art rendered with plotly in a headless Chromium (playwright).
Usage: python -m plots.fig_metric
Output: figures/metric_geometry.png
"""
import io
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import plotly.graph_objects as go
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from scipy.interpolate import RegularGridInterpolator

from dirinfo import paths
from plots.geodesic_circles import Metric

LM_ROMAN = findfont(FontProperties(family="LM Roman 10"), fallback_to_default=False)
INK = "#111111"
FACE = [[0, "#fbfbfa"], [1, "#fbfbfa"]]
LIGHT = dict(ambient=0.93, diffuse=0.22, specular=0.0, roughness=1.0, fresnel=0.0)
LPOS = dict(x=-400, y=800, z=1200)
CENTRES = [(a, e) for e in (-15, 15, 45) for a in range(-165, 180, 30)]
EYE = dict(x=-1.25, y=1.6, z=0.8)
LABELS = [(0, 0, "front"), (90, 0, "left"), (0, 75, "75°")]
PROBE_COLOURS = ["#00ff00", "#0000ff", "#ff00ff"]


def load(kind):
    """Grid, refined embedding (x right, y front, z up) and metric of one kind of embedding."""
    z = np.load(paths.results(f"embedding_{kind}_fine.npz"))
    az, el, X, J = z["az"], z["el"], z["X"], z["J"]
    up = X[:, -1].mean(0) - X[:, 0].mean(0)
    e3 = up / np.linalg.norm(up)
    f0 = X[int(np.argmin(np.abs(az))), int(np.argmin(np.abs(el)))] - X.reshape(-1, 3).mean(0)
    e2 = f0 - (f0 @ e3) * e3
    e2 /= np.linalg.norm(e2)
    X = (X - X.reshape(-1, 3).mean(0)) @ np.stack([np.cross(e2, e3), e2, e3], 1)
    return az, el, X, J


def sphere(az, el, R):
    A, E = np.meshgrid(np.radians(az), np.radians(el), indexing="ij")
    return R * np.stack([-np.cos(E) * np.sin(A), np.cos(E) * np.cos(A), np.sin(E)], -1)


def panel(az, el, X, J, scene, probe=False):
    """Plotly traces of a surface X over the (azimuth, elevation) grid: graticule every 30 deg, edges, and the
    geodesic circles of radius 1 of J; with probe, coloured markers at the label anchors."""
    aze = np.r_[az, az[0] + 360]
    Xe = np.concatenate([X, X[:1]], 0)
    f = RegularGridInterpolator((aze, el), Xe)
    N = np.cross(np.gradient(Xe, axis=0), np.gradient(Xe, axis=1))
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    g = RegularGridInterpolator((aze, el), N)
    size = np.ptp(X.reshape(-1, 3), 0).max()
    h = 0.004 * size

    def at(a, e, lift=h):
        p = np.c_[(np.asarray(a) + 180) % 360 - 180, np.clip(e, el[0], el[-1])]
        return f(p) + lift * g(p)

    def line(P, w, c=INK):
        return go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines", line=dict(color=c, width=w),
                            hoverinfo="skip", scene=scene)

    out = [go.Surface(x=Xe[..., 0], y=Xe[..., 1], z=Xe[..., 2], colorscale=FACE, surfacecolor=np.zeros(Xe.shape[:2]),
                      showscale=False, lighting=LIGHT, lightposition=LPOS, hoverinfo="skip", scene=scene)]
    t = np.linspace(-180, 180, 721)
    for e in (-30, 0, 30, 60):
        out.append(line(at(t, np.full_like(t, e)), 2.6 if e == 0 else 1.1, INK if e == 0 else "#777777"))
    s = np.linspace(el[0], el[-1], 240)
    for a in range(-180, 180, 30):
        out.append(line(at(np.full_like(s, a), s), 2.6 if a in (0, -180) else 1.1,
                        INK if a in (0, -180) else "#777777"))
    out.append(line(at(t, np.full_like(t, el[0])), 1.6))
    out.append(line(at(t, np.full_like(t, el[-1])), 1.6))
    m = Metric(az, el, J)
    for a, e in CENTRES:
        p, _ = m.circle(a, e)
        out.append(line(at(p[:, 0], p[:, 1], 2 * h), 3.2, "#9b2d1f"))
    if probe:
        for (a, e, _), col in zip(LABELS, PROBE_COLOURS):
            p = at(a, e, 0.03 * size)[0]
            out.append(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers", hoverinfo="skip", scene=scene,
                                    marker=dict(size=9, color=col, line=dict(width=0))))
    return out


def scene_box(P, dom, zoom):
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    pad = 0.14 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    k = zoom * (hi - lo) / (hi - lo).max()

    def axis(lower, upper):
        return dict(visible=False, range=[lower, upper])

    return dict(domain=dict(x=dom, y=[0.1, 1.0]), xaxis=axis(lo[0], hi[0]), yaxis=axis(lo[1], hi[1]),
                zaxis=axis(lo[2], hi[2]), aspectmode="manual", aspectratio=dict(x=k[0], y=k[1], z=k[2]),
                camera=dict(eye=EYE, up=dict(x=0, y=0, z=1), projection=dict(type="orthographic")))


def render(fig, w, h):
    """Screenshot of a plotly figure at twice the given size, as an RGB image."""
    with tempfile.TemporaryDirectory() as tmp:
        page, png = Path(tmp) / "figure.html", Path(tmp) / "figure.png"
        fig.write_html(page, include_plotlyjs=True, full_html=True)
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport=dict(width=w, height=h), device_scale_factor=2)
            pg.goto(page.as_uri())
            pg.wait_for_timeout(3000)
            pg.screenshot(path=str(png))
            b.close()
        return Image.open(png).convert("RGB")


def labelled(surface, P, fs=40):
    """One surface (az, el, X, J) in a box fitted to the points P, with the label anchors marked and labelled."""
    def figure(probe):
        fig = go.Figure(panel(*surface, "scene", probe))
        fig.update_layout(scene=scene_box(P, [0.0, 1.0], 2.3), showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                          paper_bgcolor="white")
        return fig

    a = np.asarray(render(figure(True), 1200, 820)).astype(int)
    im = render(figure(False), 1200, 820)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(LM_ROMAN, int(1.2 * fs))
    k = fs / 40
    for (_, _, lab), col in zip(LABELS, PROBE_COLOURS):
        c = np.array([int(col[i:i + 2], 16) for i in (1, 3, 5)])
        ys, xs = np.where(np.abs(a - c).sum(-1) < 60)
        if len(xs):
            x, y = xs.mean(), ys.mean()
            l, t, r, b = d.textbbox((0, 0), lab, font=font)
            tx, ty = x - (l + r) / 2, y + 18 * k - t
            d.rectangle([tx + l - 6 * k, ty + t - 6 * k, tx + r + 6 * k, ty + b + 6 * k], fill="white")
            d.text((tx, ty), lab, fill=INK, font=font)
            d.ellipse([x - 5 * k, y - 5 * k, x + 5 * k, y + 5 * k], fill=INK)
    return im


def caption(s, px):
    """Text with mathtext in LM Roman 10 and Computer Modern math, font size px pixels, as an RGBA image."""
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    buf = io.BytesIO()
    mathtext.math_to_image(s, buf, prop=FontProperties(fname=LM_ROMAN, size=px), dpi=72, format="png", color=INK)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


def crop(im, pad=40):
    g = np.asarray(im).astype(int)
    ys, xs = np.where((g < 245).any(-1))
    return im.crop((xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad))


def main():
    A, B = load("cues"), load("cues125")
    P = np.concatenate([A[2].reshape(-1, 3), B[2].reshape(-1, 3)])
    panels = [None] + [crop(labelled(S, np.concatenate([P, -P]))) for S in (A, B)]
    # the sphere is drawn at 0.8 of the height of the larger surface; its labels are sized to match after scaling
    az, el, _, J = A
    S = sphere(az, el, 1.0)
    PS = np.concatenate([S.reshape(-1, 3), -S.reshape(-1, 3)])
    h = max(p.height for p in panels[1:])
    s = 0.8 * h / crop(labelled((az, el, S, J), PS)).height
    sph = crop(labelled((az, el, S, J), PS, 40 / s))
    panels[0] = sph.resize((int(sph.width * s), int(sph.height * s)), Image.LANCZOS)
    gap, cap = 40, 120
    W = sum(p.width for p in panels) + gap * 2
    H = max(p.height for p in panels)
    C = Image.new("RGB", (W, H + cap), "white")
    x = 0
    captions = ("(a) direction sphere", "(b) $d'$ distances, fitted noise", "(c) $d'$ distances, 1.25 dB")
    for p, txt in zip(panels, captions):
        C.paste(p, (x, (H - p.height) // 2))
        t = caption(txt, 54)
        C.paste(t, (x + (p.width - t.width) // 2, H + 30), t)
        x += p.width + gap
    C.save(paths.figure("metric_geometry.png"))


if __name__ == "__main__":
    main()
