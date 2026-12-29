#!/usr/bin/env python3
"""All figures Fig2-Fig8 of the revised JIIM manuscript, in English (same style as figure_style.py).

  python figures/make_figures.py --lang en --out <output folder>
Fig. 1 (protocol diagram) is drawn in LaTeX. Function names keep the historical numbering; files are named from FIGURES:
Fig2 lung noise error, Fig3 CT slice, Fig4 NPS, Fig5 dose levels, Fig6 model comparison, Fig7 FROC, Fig8 strata.

Fig2  lung noise error: (a) Mayo, 40 patients, M5, M1-M4, PIDA (R5, E2P.2); (b) phantoms (E4).
Fig6  CPM difference vs M5: initial comparison, replication, lung matching, local map, factorial design
      (R3/R4, mean of two realizations) and PIDA (E2P.3); all scans and the <=150 HU stratum.
Fig3  Mayo slice C099 (rule fixed in advance: RNR closest to the median), same window and scale for all models;
      third row: 96 x 96-pixel detail centred on the centroid of the lung mask in the left half of the image;
      fourth row (added 29 Dec 2026): the same detail of the added noise, on the same [-500, 500] HU scale.
Fig4  absolute and normalised radial NPS, lung/tissue noise ratio and z-correlation (f7_curves.json).
Fig7  FROC curves from the out-of-fold predictions (results/predictions/step4); the CPM of each curve is checked
      against the R1 audit (audit_conditions.csv) before drawing.
No number is typed by hand; the script prints the values it draws.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figure_style as B  # noqa: E402  (stil pooled, paleta, J(), dots(), style(), save())

plt = B.plt
R = B.R
BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID, W = B.BLUE, B.ORANGE, B.AQUA, B.GRAY, B.INK, B.INK2, B.GRID, B.W
PURPLE = "#7a5195"  # PIDA; also distinguished by marker/line, not only by colour

AC = ()
REV = AC + ("09_factorial_and_pida", "results")

T = {
    "en": {
        "dec": ".", "a": "(a)", "b": "(b)", "c": "(c)", "d": "(d)",
        "M5": "M5, virtual sinogram", "M1": "M1, white uniform", "M2": "M2, NPS uniform",
        "M3": "M3, white + local map", "M4": "M4, NPS + local map", "PG": "PIDA, global matching",
        "PL": "PIDA, lung matching", "Mayo": "Mayo reference (10 %)", "full": "Original",
        "small": "Small phantom", "medium": "Medium phantom", "large": "Large phantom",
        "x_lung": "Lung noise error vs reference (%)",
        "x_core": "CPM difference vs virtual-sinogram simulation (95 % CI)",
        "g_init": "Initial comparison", "g_rep": "Replication", "g_lung": "Lung matching",
        "g_map": "Local map", "g_fact": "Factorial design (2 realizations)", "g_pida": "PIDA",
        "r_e1": "M5, realization 2", "r_e2n": "M2", "r_e2w": "M1", "r_e2v": "M4 (1 realization)",
        "r_pg": "global matching", "r_pl": "lung matching",
        "le150": "Simulated noise ≤150 HU (593)", "all": "All scans (888)",
        "img": "Image", "res": "Added noise", "zoom": "Detail", "zres": "Noise detail",
        "nps_abs": "NPS (HU² mm²)", "nps_norm": "Normalized NPS (mm²)", "freq": "Spatial frequency (mm$^{-1}$)",
        "rnr": "Lung / soft-tissue noise ratio", "lag": "Distance along z (slices)",
        "zc": "Correlation along z",
        "fp": "False positives per scan", "sens": "Sensitivity",
        "orig": "Original", "m5f": "M5 (10 %)", "m2f": "M2, tissue-matched", "m2l": "M2, lung-matched",
        "m4f": "M4 (local map)", "pgf": "PIDA, global matching",
    },
}

# colour, marker, line: the same in all figures
STY = {"Mayo": (INK, "o", "-"), "M5": (BLUE, "o", "-"), "M1": (AQUA, "D", ":"), "M2": (ORANGE, "s", "-"),
       "M3": (AQUA, "v", "--"), "M4": (ORANGE, "^", "--"), "PIDA_global": (PURPLE, "P", "-."),
       "PIDA_lung": (PURPLE, "X", ":")}


def lab(t, k):
    return {"PIDA_global": t["PG"], "PIDA_lung": t["PL"]}.get(k, t.get(k, k))


def pnl(ax, s):
    ax.set_title(s, loc="left", fontsize=8, fontweight="bold")


def dec_y(ax, t):
    if t["dec"] == ",":
        ax.yaxis.set_major_formatter(B.matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))


# ------------------------------------------------------------------------------------------------- Fig2
def fig2_lung(t, out, name):
    r5 = B.J(*(REV + ("r5_m1_m4", "r5_summary.json")))["methods"]
    e2 = B.J(*(REV + ("e2p2_pida", "e2p2_summary.json")))["methods"]
    e4 = B.J(*(AC + ("01_phantoms", "results_e4", "e4_summary.json")))["sizes"]
    rows = [("M5", r5["M5"]), ("M1", r5["M1"]), ("M2", r5["M2"]), ("M3", r5["M3"]), ("M4", r5["M4"]),
            ("PIDA_global", e2["PIDA_global"])]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ys = list(range(len(rows) - 1, -1, -1))
    for y, (k, m) in zip(ys, rows):
        v = m["sigma_lung_err_pct"]
        c, mk, _ = STY[k]
        B.dots(ax[0], [y], [(v["median"], v["CI95"])], c, mk)
        print(f"  Fig2a {k:12s} lung {v['median']:+.2f} [{v['CI95'][0]:+.2f}; {v['CI95'][1]:+.2f}] %")
    ax[0].set_yticks(ys, [lab(t, k) for k, _ in rows])
    pnl(ax[0], t["a"])
    B.style(ax[0], t["x_lung"])
    sizes = [("small", t["small"]), ("medium", t["medium"]), ("large", t["large"])]
    base = [2, 1, 0]
    for (k4, key), off in zip((("sim", "M5"), ("nps", "M2"), ("white", "M1")), (0.22, 0.0, -0.22)):
        vals = [(e4[s]["dose_0.1"][k4]["error_lung_pct"], e4[s]["dose_0.1"][k4]["error_lung_CI95"])
                for s, _ in sizes]
        c, mk, _ = STY[key]
        B.dots(ax[1], [b + off for b in base], vals, c, mk, lab(t, key))
    ax[1].set_yticks(base, [s[1] for s in sizes])
    pnl(ax[1], t["b"])
    B.style(ax[1], t["x_lung"])
    for a in ax:
        B.decimal_axis(a, t)
    h, lb = ax[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(h, lb, frameon=False, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    B.save(fig, out, name, tl_rect=(0, 0.09, 1, 1))


# ------------------------------------------------------------------------------------------------- Fig4
def fig4_core(t, out, name):
    a7 = B.J(*(AC + ("06_nodule_level", "results", "a7", "a7_strata_experiments.json")))["pairs"]
    r4 = B.J(*(REV + ("paper1", "r4_contrasts", "r4_contrasts.json")))["factorial"]
    r2 = B.J(*(REV + ("paper1", "r2_threshold_hu", "r2_threshold_hu.json")))["strata"]

    def a7v(k, s):
        return a7[k][s]["delta"], a7[k][s]["CI95"]

    def r4v(k, s):
        return r4[s][k]["mean_realizations"], r4[s][k]["CI95"]

    def r2v(k, s):
        p = r2[s]["pairs"][k]
        return p["delta"], p["CI95"]

    A7 = {"all": "all", "le": "noise 10% <=150 HU"}
    R4 = {"all": "all", "le": "<=150 HU"}
    R2 = {"all": "all", "le": "<= 150 HU"}
    rows = [  # (group, label, function, key, model for the style)
        ("g_init", "r_e1", a7v, "dose_10 -> E1_sino_d10_s2", "M5", A7),
        ("g_init", "r_e2n", a7v, "dose_10 -> E2_nps_d10", "M2", A7),
        ("g_init", "r_e2w", a7v, "dose_10 -> E2_white_d10", "M1", A7),
        ("g_rep", "r_e2n", a7v, "E1_sino_d10_s2 -> E2R_nps_d10_s2", "M2", A7),
        ("g_rep", "r_e2w", a7v, "E1_sino_d10_s2 -> E2R_white_d10_s2", "M1", A7),
        ("g_lung", "r_e2n", a7v, "dose_10 -> E2L_nps_d10", "M2", A7),
        ("g_lung", "r_e2w", a7v, "dose_10 -> E2L_white_d10", "M1", A7),
        ("g_map", "r_e2v", a7v, "dose_10 -> E2V_nps_d10", "M4", A7),
        ("g_fact", "M1", r4v, "M1-M5", "M1", R4),
        ("g_fact", "M2", r4v, "M2-M5", "M2", R4),
        ("g_fact", "M3", r4v, "M3-M5", "M3", R4),
        ("g_fact", "M4", r4v, "M4-M5", "M4", R4),
        ("g_pida", "r_pg", r2v, "PIDA global - M5", "PIDA_global", R2),
        ("g_pida", "r_pl", r2v, "PIDA lung - M5", "PIDA_lung", R2),
    ]
    ys, y, prev, seps = [], 0.0, None, []
    for g, *_ in rows:
        if prev is not None and g != prev:
            y -= 0.55
            seps.append(y + 0.775)
        ys.append(y)
        y -= 1.0
        prev = g
    labels = []
    for g, l, *_ in rows:
        labels.append(f"{t[g]}: {t.get(l, l) if l not in ('M1', 'M2', 'M3', 'M4') else l}")
    fig, ax = plt.subplots(1, 2, figsize=(W, 4.9), sharey=True)
    for a, s, title in ((ax[0], "all", t["a"] + "  " + t["all"]), (ax[1], "le", t["b"] + "  " + t["le150"])):
        for yy, (g, l, fn, k, st, keys) in zip(ys, rows):
            v = fn(k, keys[s])
            c, mk, _ = STY[st]
            B.dots(a, [yy], [v], c, mk)
            print(f"  Fig4 {s:3s} {g:7s} {l:6s} {v[0]:+.4f} [{v[1][0]:+.4f}; {v[1][1]:+.4f}]")
        for h in seps:
            a.axhline(h, color=GRID, lw=0.8)
        pnl(a, title)
        B.style(a, "")
        B.decimal_axis(a, t)
    ax[0].set_yticks(ys, labels)
    fig.supxlabel(t["x_core"], fontsize=8, y=0.01)
    fig.tight_layout()
    B.save(fig, out, name, tl_rect=(0, 0, 1, 1))


# ------------------------------------------------------------------------------------------------- Fig6
def fig6_ct(t, out, name):
    z = np.load(os.path.join(R, *(REV + ("f6_f7", "f6_slice.npz"))))
    results = B.J(*(REV + ("f6_f7", "f6_f7_summary.json")))
    full = z["full"]
    cols = [("Mayo", z["mayo10"]), ("M5", z["M5"]), ("M1", z["M1"]), ("M2", z["M2"]), ("M3", z["M3"]),
            ("M4", z["M4"]), ("PIDA_global", z["PIDA_global"])]
    body = full > -500
    yy, xx = np.nonzero(body)
    pad = 6
    y0, y1 = max(yy.min() - pad, 0), min(yy.max() + pad, full.shape[0])
    x0, x1 = max(xx.min() - pad, 0), min(xx.max() + pad, full.shape[1])
    crop = (slice(y0, y1), slice(x0, x1))
    lo, hi = -1350, 150  # lung window (L -600, W 1500), the same for all images
    rlim = 500           # added noise: the same [-500, 500] HU scale for all models (~2 SD for Mayo)
    n = len(cols) + 1
    asp = (y1 - y0) / (x1 - x0)
    cw = (W - 0.35) / n
    # detail: a 96 x 96-pixel square centred on the centroid of the lung mask in the left half of the image (rule)
    half = 48
    left = z["lung"].copy()
    left[:, full.shape[1] // 2:] = False
    cy, cx = (int(round(v.mean())) for v in np.nonzero(left))
    cy = min(max(cy, half), full.shape[0] - half)
    cx = min(max(cx, half), full.shape[1] - half)
    zc = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    fig, ax = plt.subplots(4, n, figsize=(W, cw * (2 * asp + 2) + 0.7),
                           gridspec_kw={"height_ratios": [asp, asp, 1, 1]})
    ax[0, 0].imshow(np.clip(full[crop], lo, hi), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    g = (np.clip(full[crop], lo, hi) - lo) / (hi - lo)
    rgb = np.repeat(g[..., None], 3, axis=2)  # blending done here (EPS has no transparency)
    for m, col in ((z["lung"][crop], (0.16, 0.47, 0.84)), (z["tissue"][crop], (0.92, 0.41, 0.20))):
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.asarray(col)
    ax[1, 0].imshow(rgb, interpolation="nearest")
    ax[0, 0].set_title(t["full"], fontsize=7)
    ax[1, 0].set_title("ROI" if t["dec"] == "." else "Regions", fontsize=7)
    ax[0, 0].add_patch(plt.Rectangle((cx - half - x0, cy - half - y0), 2 * half, 2 * half, fill=False,
                                     edgecolor=(0.95, 0.75, 0.10), lw=0.8))
    ax[2, 0].imshow(np.clip(full[zc], lo, hi), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    # row 4, column 1: the regions in the detail, same colours as in row 2
    g2 = (np.clip(full[zc], lo, hi) - lo) / (hi - lo)
    rgb2 = np.repeat(g2[..., None], 3, axis=2)
    for m, col in ((z["lung"][zc], (0.16, 0.47, 0.84)), (z["tissue"][zc], (0.92, 0.41, 0.20))):
        rgb2[m] = 0.45 * rgb2[m] + 0.55 * np.asarray(col)
    ax[3, 0].imshow(rgb2, interpolation="nearest")
    for j, (k, img) in enumerate(cols, start=1):
        ax[0, j].imshow(np.clip(img[crop], lo, hi), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        im = ax[1, j].imshow((img - full)[crop], cmap="gray", vmin=-rlim, vmax=rlim, interpolation="nearest")
        ax[2, j].imshow(np.clip(img[zc], lo, hi), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax[3, j].imshow((img - full)[zc], cmap="gray", vmin=-rlim, vmax=rlim, interpolation="nearest")
        title = {"Mayo": ("Mayo 10 %" if t["dec"] == "," else "Ref. 10 %"), "PIDA_global": "PIDA glob."}.get(k, k)
        ax[0, j].set_title(title, fontsize=7)
        d = (img - full)
        print(f"  Fig6 {k:12s} lung noise SD {d[z['lung']].std():6.1f} HU, tissue {d[z['tissue']].std():6.1f} HU")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax[0, 0].set_ylabel(t["img"], fontsize=7)
    ax[1, 0].set_ylabel(t["res"], fontsize=7)
    ax[2, 0].set_ylabel(t["zoom"], fontsize=7)
    ax[3, 0].set_ylabel(t["zres"], fontsize=7)
    fig.subplots_adjust(left=0.03, right=0.93, top=0.93, bottom=0.01, wspace=0.04, hspace=0.10)
    pos = ax[1, n - 1].get_position()
    cax = fig.add_axes([0.945, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(im, cax=cax, ticks=[-rlim, 0, rlim])
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_ticklabels([f"−{rlim}", "0", f"{rlim}"])
    cb.set_label("HU", fontsize=7)
    print(f"  Fig6 patient {results['f6_patient']} (rule: {results['f6_rule']}), RNR {results['f6_rnr']:.3f}")
    print(f"  Fig6 detail: rows {cy - half}-{cy + half}, columns {cx - half}-{cx + half} "
          f"({2 * half * float(z['sp'][0]):.0f} mm square)")
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), pad_inches=0.01, dpi=600)
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=600, pad_inches=0.01)
    plt.close(fig)
    print(f"  {out}\\{name}.pdf/.eps/.png")


# ------------------------------------------------------------------------------------------------- Fig7
def fig7_nps(t, out, name):
    f7 = B.J(*(REV + ("f6_f7", "f7_curves.json")))
    mods = ["Mayo", "M5", "M1", "M2", "M3", "M4", "PIDA_global"]
    pats = sorted(f7)
    valid = [p for p in pats if all(len(f7[p][m]["nps"]) > 1 and np.isfinite(f7[p][m]["nps"]).all() for m in mods)]
    L = min(len(f7[p]["Mayo"]["nps_f"]) for p in valid)
    f = np.asarray(f7[valid[0]]["Mayo"]["nps_f"][:L])
    for p in valid:
        assert np.allclose(f7[p]["Mayo"]["nps_f"][:L], f), "NPS bins differ between patients"
    print(f"  Fig7 NPS: {len(valid)} patients with a valid NPS out of {len(pats)}; {L} common bins, f max {f[-1]:.3f}")
    fig, ax = plt.subplots(1, 4, figsize=(W, 2.35), gridspec_kw={"width_ratios": [1, 1, 1.05, 1]})
    for m in mods:
        c, mk, ls = STY[m]
        A = np.array([f7[p][m]["nps"][:L] for p in valid])
        Nn = A / (A.sum(1, keepdims=True) * (f[1] - f[0]))
        ax[0].plot(f, np.median(A, 0), color=c, ls=ls, lw=1.1, label=lab(t, m))
        ax[1].plot(f, np.median(Nn, 0), color=c, ls=ls, lw=1.1)
        rnr = np.array([f7[p][m]["sigma_lung"] / f7[p][m]["sigma_tissue"] for p in pats])
        zc = np.array([[f7[p][m]["zcorr"][str(k)] for k in (1, 2, 3, 4)] for p in pats])
        print(f"  Fig7 {m:12s} RNR median {np.nanmedian(rnr):.3f} | z-corr {np.round(np.nanmedian(zc, 0), 4)}")
        ax[3].plot([1, 2, 3, 4], np.nanmedian(zc, 0), color=c, ls=ls, marker=mk, ms=3.5, lw=1.0, mew=0)
    ys = list(range(len(mods) - 1, -1, -1))
    for y, m in zip(ys, mods):
        c, mk, _ = STY[m]
        rnr = np.array([f7[p][m]["sigma_lung"] / f7[p][m]["sigma_tissue"] for p in pats])
        q = np.nanpercentile(rnr, [25, 50, 75])
        ax[2].errorbar([q[1]], [y], xerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt=mk, color=c, ms=4.5, mew=0,
                       elinewidth=1.2, capsize=0)
    ax[2].axvline(np.nanmedian([f7[p]["Mayo"]["sigma_lung"] / f7[p]["Mayo"]["sigma_tissue"] for p in pats]),
                  color=INK2, lw=0.6, ls="--")
    ax[2].set_yticks(ys, ["Mayo"] + mods[1:-1] + ["PIDA"])
    ax[2].spines[["top", "right"]].set_visible(False)
    ax[2].tick_params(axis="y", length=0)
    ax[2].grid(axis="x", color=GRID, lw=0.5)
    ax[2].set_axisbelow(True)
    ax[2].set_xlabel(t["rnr"])
    for a in (ax[0], ax[1]):
        a.set_xlabel(t["freq"])
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color=GRID, lw=0.5)
        a.set_axisbelow(True)
        a.set_xlim(0, f[-1])
    ax[0].set_ylabel(t["nps_abs"])
    ax[1].set_ylabel(t["nps_norm"])
    ax[3].set_xlabel(t["lag"])
    ax[3].set_ylabel(t["zc"])
    ax[3].set_xticks([1, 2, 3, 4])
    ax[3].spines[["top", "right"]].set_visible(False)
    ax[3].grid(color=GRID, lw=0.5)
    ax[3].set_axisbelow(True)
    for a, p in zip(ax, (t["a"], t["b"], t["c"], t["d"])):
        pnl(a, p)
    for a in ax:
        B.decimal_axis(a, t)
    for a in (ax[0], ax[1], ax[3]):
        dec_y(a, t)
    h, lb = ax[0].get_legend_handles_labels()
    lb = [x if x != lab(t, "PIDA_global") else t["PG"] for x in lb]
    lb[0] = t["Mayo"]
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(h, lb, frameon=False, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    B.save(fig, out, name, tl_rect=(0, 0.13, 1, 1))


# ------------------------------------------------------------------------------------------------- Fig8
def froc_curves(t):
    sys.path.insert(0, os.path.join(HERE, "..", "evaluation"))
    import froc_luna16 as fr
    ev = os.path.join(R, "luna16_evaluation")  # LUNA16 annotations.csv, annotations_excluded.csv
    ann = fr.read_rows(os.path.join(ev, "annotations.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    exc = fr.read_rows(os.path.join(ev, "annotations_excluded.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    step4 = os.path.join(R, *(AC + ("predictions", "step4")))
    series = [s["uid"] for s in B.J(*(AC + ("predictions", "step4", "selections", "all_888.json")))["scans"]]
    noise = B.J(*(AC + ("predictions", "step5", "noise_simulated_measured.json")))["scans"]
    le150 = [s for s in series if noise[s]["sigma_d0.1"] <= 150.0]
    audit = {r["condition"]: r for r in csv.DictReader(open(os.path.join(
        R, *(REV + ("paper1", "r1_audit_cpm", "audit_conditions.csv"))), encoding="utf-8"))}
    conds = [("original", "orig", INK, "-", "o"), ("dose_10", "m5f", BLUE, "-", "o"),
             ("E2_nps_d10", "m2f", ORANGE, "-", "s"), ("E2L_nps_d10", "m2l", ORANGE, ":", "s"),
             ("E2V_nps_d10", "m4f", ORANGE, "--", "^"), ("PIDA_global_d10", "pgf", PURPLE, "-.", "P")]
    res = {}
    for c, *_ in conds:
        cand = fr.read_rows(os.path.join(step4, c, "detection", "result_all.csv"), ["coordX", "coordY", "coordZ",
                                                                                  "probability"])
        per = {s: fr.per_scan_outcomes(ann.get(s, []), exc.get(s, []), cand.get(s, [])) for s in series}
        res[c] = {}
        for key, scans in (("all", series), ("le", le150)):
            tp = [x for s in scans for x in per[s][0]]
            fp = [x for s in scans for x in per[s][1]]
            fps, sens = fr.froc_from_scores(tp, fp, len(scans))
            pts = fr.sens_at(fps, sens)
            res[c][key] = (np.asarray(fps), np.asarray(sens), float(np.mean(pts)))
        ok = abs(res[c]["all"][2] - float(audit[c]["CPM"])) < 1e-9
        print(f"  Fig8 {c:16s} CPM {res[c]['all'][2]:.4f} (audit R1 {float(audit[c]['CPM']):.4f}: "
              f"{'OK' if ok else 'DIFFERENT'}) | <=150 HU: {res[c]['le'][2]:.4f} | FP max {res[c]['all'][0].max():.2f}")
        if not ok:
            sys.exit("the curve CPM differs from the R1 audit: the figure is not drawn")
    print(f"  Fig8 stratum <=150 HU: {len(le150)} scans")
    return conds, res


def fig8_froc(t, out, name):
    conds, res = froc_curves(t)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
    for a, key, title in ((ax[0], "all", t["a"] + "  " + t["all"]), (ax[1], "le", t["b"] + "  " + t["le150"])):
        for c, l, col, ls, mk in conds:
            fps, sens, _ = res[c][key]
            o = np.argsort(fps, kind="stable")
            fps, sens = fps[o], sens[o]
            m = (fps > 0) & (fps <= 8.0)
            a.plot(fps[m], sens[m], color=col, ls=ls, lw=1.1, label=t[l])
            fmax = fps.max()
            if fmax < 8.0:  # beyond the last point reached the sensitivity is held constant (LUNA16 rule)
                a.plot([fmax, 8.0], [sens[-1], sens[-1]], color=col, ls=ls, lw=0.6, alpha=0.5)
            pts = np.interp([0.125, 0.25, 0.5, 1, 2, 4, 8], fps, sens)
            a.plot([0.125, 0.25, 0.5, 1, 2, 4, 8], pts, ls="none", marker=mk, ms=3, color=col, mew=0)
        a.set_xscale("log", base=2)
        a.set_xticks([0.125, 0.25, 0.5, 1, 2, 4, 8], ["1/8", "1/4", "1/2", "1", "2", "4", "8"])
        a.set_xlim(0.1, 9)
        a.set_ylim(0.6, 1.0)
        a.set_xlabel(t["fp"])
        a.grid(color=GRID, lw=0.5)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        pnl(a, title)
    ax[0].set_ylabel(t["sens"])
    dec_y(ax[0], t)
    h, lb = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(h, lb, frameon=False, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    B.save(fig, out, name, tl_rect=(0, 0.13, 1, 1))


def from_old(fn):
    """The dose and strata figures from figure_style.py, unchanged, saved under the names of the revised manuscript."""
    def run(t, out, name):
        orig = B.save
        B.save = lambda fig, o, _n, tl_rect=None: orig(fig, o, name, tl_rect)
        try:
            fn(B.T["en"], out)
        finally:
            B.save = orig
    return run


# numbering of the revised manuscript = order of first citation (Fig. 1 = TikZ diagram)
FIGURES = {"2": (fig2_lung, "Fig2"), "3": (fig6_ct, "Fig3"), "4": (fig7_nps, "Fig4"),
          "5": (from_old(B.fig3_dose), "Fig5"), "6": (fig4_core, "Fig6"), "7": (fig8_froc, "Fig7"),
          "8": (from_old(B.fig5_strata), "Fig8")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en"], default="en")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="figure numbers in the manuscript, e.g. --only 3 4")
    a = ap.parse_args()
    t = T[a.lang]
    print(f"font: {B.SANS}")
    for k in (a.only or list(FIGURES)):
        fn, name = FIGURES[k]
        fn(t, a.out, name)
