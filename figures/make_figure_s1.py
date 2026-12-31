#!/usr/bin/env python3
"""Fig. S1 of Supplementary Material 1: one LUNA16 slice with the BONE kernel, all noise models at 10 %.

Scan and slice follow the rule fixed before the E-C1 run (header of the E-C1 LUNA16 script); the input is the slice file
that script saves. Same lung window for all images and one noise scale for all models. The images are drawn before the
detector preprocessing (stage F).
  python make_figure_s1.py <slice .npz> <output .pdf>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

z = np.load(sys.argv[1])
full = z["full"]
models = ["M5", "M1", "M2", "M3", "M4", "PIDA_global"]
yy, xx = np.nonzero(full > -500)
y0, y1, x0, x1 = max(yy.min() - 6, 0), yy.max() + 6, max(xx.min() - 6, 0), xx.max() + 6
crop = (slice(y0, y1), slice(x0, x1))
lo, hi, lim, half = -1350, 150, 1000, 48
left = z["lung"].copy()
left[:, full.shape[1] // 2:] = False
cy, cx = (int(round(v.mean())) for v in np.nonzero(left))
det = (slice(cy - half, cy + half), slice(cx - half, cx + half))
n, asp, w = len(models) + 1, (y1 - y0) / (x1 - x0), 6.9
cw = (w - 0.4) / n
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7})
fig, ax = plt.subplots(4, n, figsize=(w, cw * (2 * asp + 2) + 0.4), gridspec_kw={"height_ratios": [asp, asp, 1, 1]})


def roi(c):
    g = (np.clip(full[c], lo, hi) - lo) / (hi - lo)
    rgb = np.repeat(g[..., None], 3, axis=2)
    for m, col in ((z["lung"][c], (0.16, 0.47, 0.84)), (z["tissue"][c], (0.92, 0.41, 0.20))):
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.asarray(col)
    return rgb


for i, c in ((0, crop), (2, det)):
    ax[i, 0].imshow(full[c], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    ax[i + 1, 0].imshow(roi(c), interpolation="nearest")
ax[0, 0].set_title("Original", fontsize=7)
ax[0, 0].add_patch(plt.Rectangle((cx - half - x0, cy - half - y0), 2 * half, 2 * half, fill=False,
                                 edgecolor=(0.95, 0.75, 0.10), lw=0.8))
for j, m in enumerate(models, 1):
    d = z[m] - full
    print(f"{m:12s} added noise SD: lung {d[z['lung']].std():.1f} HU, tissue {d[z['tissue']].std():.1f} HU")
    ax[0, j].set_title("PIDA glob." if m == "PIDA_global" else m, fontsize=7)
    for i, c in ((0, crop), (2, det)):
        ax[i, j].imshow(z[m][c], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        im = ax[i + 1, j].imshow(d[c], cmap="gray", vmin=-lim, vmax=lim, interpolation="nearest")
for a in ax.ravel():
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
for i, name in enumerate(("Image", "Added noise", "Detail", "Noise detail")):
    ax[i, 0].set_ylabel(name, fontsize=7)
fig.subplots_adjust(left=0.03, right=0.925, top=0.95, bottom=0.01, wspace=0.04, hspace=0.05)
p = ax[1, n - 1].get_position()
cb = fig.colorbar(im, cax=fig.add_axes([0.935, p.y0, 0.012, p.height]), ticks=[-lim, 0, lim])
cb.set_label("HU", fontsize=7, labelpad=-4)
cb.ax.tick_params(labelsize=6, length=2)
print("detail:", 2 * half * float(z["sp"][0]), "mm")
fig.savefig(sys.argv[2], dpi=300)
fig.savefig(sys.argv[2].replace(".pdf", ".png"), dpi=150)
