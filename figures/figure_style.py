#!/usr/bin/env python3
"""Figures of the JIIM manuscript (Fig. 5 dose levels, Fig. 8 strata), in English or Romanian, plus the shared style.

JIIM style: no title drawn in the figure, panel letters (a), (b), sans font (Arial if available), width 174 mm;
files Fig*.pdf (for LaTeX), .eps (for submission) and .png. Every value is read from the result JSON files.

  python figures/figure_style.py --lang en --out <output folder>
Results are read from results/ (set NOISE_STUDY_RESULTS to read freshly produced ones, e.g. experiments/).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("NOISE_STUDY_RESULTS", os.path.normpath(os.path.join(HERE, "..", "results")))
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"  # validated palette
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
W = 174 / 25.4  # full-width figure (inch)

SANS = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.size": 8, "font.family": SANS, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "ps.fonttype": 42})

T = {
    "ro": {
        "d50": "50 % din doza achiziționată", "d25": "25 %", "d10a": "10 %, realizarea 1", "d10b": "10 %, realizarea 2",
        "x092": "10 %, amplitudine × 0,92", "x108": "10 %, amplitudine × 1,08",
        "m40": "40 mAs (expunere fixă)", "m20": "20 mAs (expunere fixă)",
        "x_dose": "Variația CPM față de imaginile originale (IC 95 %, bootstrap pereche, 888 de scanări)",
        "sino": "Sinogramă virtuală", "nps": "Zgomot în imagine, textură NPS", "white": "Zgomot în imagine, alb",
        "pat": "(a)", "ph": "(b)",
        "x_lung": "Eroarea zgomotului pulmonar față de referință (%)",
        "small": "Fantomă mică", "medium": "Fantomă medie", "large": "Fantomă mare",
        "all": "(a)", "le150": "(b)",
        "e1": "Sinogramă virtuală, realizarea 2\n(față de realizarea 1)",
        "e2n": "Potrivire în țesut, NPS", "e2w": "Potrivire în țesut, alb",
        "e2rn": "Replicare, NPS (față de realizarea 2)", "e2rw": "Replicare, alb",
        "e2ln": "Egalare în plămân, NPS", "e2lw": "Egalare în plămân, alb", "e2v": "Hartă locală, NPS",
        "x_core": "Diferența de CPM față de simulatorul cu sinogramă virtuală (IC 95 %)",
        "bone": "Kernel BONE (220)", "other": "Alte kerneluri (668)",
        "gt150": "Zgomot simulat >150 HU (295)", "le150s": "Zgomot simulat ≤150 HU (593)",
        "l10": "10 % din doza achiziționată", "l20": "20 mAs (expunere fixă)",
        "x_strata": "Variația CPM față de imaginile originale (IC 95 %, bootstrap pereche)",
        "dec": ",",
    },
    "en": {
        "d50": "50 % of acquired dose", "d25": "25 %", "d10a": "10 %, realization 1", "d10b": "10 %, realization 2",
        "x092": "10 %, amplitude × 0.92", "x108": "10 %, amplitude × 1.08",
        "m40": "40 mAs (fixed exposure)", "m20": "20 mAs (fixed exposure)",
        "x_dose": "Change in CPM vs original images (95 % CI, paired bootstrap, 888 scans)",
        "sino": "Virtual sinogram", "nps": "Image-domain, NPS texture", "white": "Image-domain, white",
        "pat": "(a)", "ph": "(b)",
        "x_lung": "Lung noise error vs reference (%)",
        "small": "Small phantom", "medium": "Medium phantom", "large": "Large phantom",
        "all": "(a)", "le150": "(b)",
        "e1": "Virtual sinogram, realization 2\n(vs realization 1)",
        "e2n": "Tissue-matched, NPS", "e2w": "Tissue-matched, white",
        "e2rn": "Replication, NPS (vs realization 2)", "e2rw": "Replication, white",
        "e2ln": "Lung-matched, NPS", "e2lw": "Lung-matched, white", "e2v": "Local map, NPS",
        "x_core": "CPM difference vs virtual-sinogram simulation (95 % CI)",
        "bone": "BONE kernel (220)", "other": "Other kernels (668)",
        "gt150": "Simulated noise >150 HU (295)", "le150s": "Simulated noise ≤150 HU (593)",
        "l10": "10 % of acquired dose", "l20": "20 mAs (fixed exposure)",
        "x_strata": "Change in CPM vs original images (95 % CI, paired bootstrap)",
        "dec": ".",
    },
}

P4 = ("04_dose_levels", "rezultate")
P9 = ("07_control_experiments", "rezultate")
P7 = ("06_nodule_level", "rezultate")


def J(*p):
    with open(os.path.join(R, *p), encoding="utf-8") as f:
        return json.load(f)


def cmp(path):
    j = J(*path)
    return j["delta_CPM"], j["delta_CPM_95CI_paired_bootstrap"]


def style(ax, xlabel):
    ax.axvline(0, color=INK2, lw=0.7)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)


def dots(ax, ys, vals, color, marker, label=None):
    x = [v[0] for v in vals]
    lo = [v[0] - v[1][0] for v in vals]
    hi = [v[1][1] - v[0] for v in vals]
    ax.errorbar(x, ys, xerr=[lo, hi], fmt=marker, color=color, ms=5, mew=0, elinewidth=1.3, capsize=0, label=label,
                zorder=3)


def fmt(v, t):
    return f"{v:+.3f}".replace(".", t["dec"]).replace("-", "−")


def decimal_axis(ax, t):
    if t["dec"] == ",":
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))


def fit_width(fig, tl_rect=None):
    """Shrinks the figure until the final box (bbox tight, with labels) is at most 174 mm wide: JIIM scales figures
    to 174 mm, and a wider figure would end up with text below 8 pt."""
    import io
    import re as _re
    for _ in range(6):
        buf = io.BytesIO()  # width measured exactly as it will be saved (PDF backend, bbox tight)
        fig.savefig(buf, format="pdf", bbox_inches="tight", pad_inches=0.01)
        box = _re.search(rb"/MediaBox \[\s*([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", buf.getvalue())
        tight = (float(box.group(3)) - float(box.group(1))) / 72
        if tight <= W - 0.01:
            return
        w, h = fig.get_size_inches()
        fig.set_size_inches(w - (tight - W) - 0.03, h)
        if tl_rect is not None:
            fig.tight_layout(rect=tl_rect)


def save(fig, out, name, tl_rect=None):
    os.makedirs(out, exist_ok=True)
    fit_width(fig, tl_rect)
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=600, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"  {out}\\{name}.pdf/.eps/.png")


def fig2_lung(t, out):
    e3 = J("02_mayo_validation", "rezultate_mayo",
           "e3_comparatori", "e3_rezumat.json")["metode"]
    e4 = J("01_phantoms", "rezultate_e4",
           "e4_rezumat.json")["sizes"]
    meth = [("ours", "sim", t["sino"], BLUE, "o"), ("nps_calibrat", "nps", t["nps"], ORANGE, "s"),
            ("white_calibrat", "white", t["white"], AQUA, "D")]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), sharex=True, gridspec_kw={"width_ratios": [1, 1.15]})
    for i, (k3, _, lab, col, mk) in enumerate(meth):
        v = e3[k3]["sigma_lung_err_pct"]
        dots(ax[0], [2 - i], [(v["mediana"], v["IC95"])], col, mk, lab)
    ax[0].set_yticks([2, 1, 0], [m[2] for m in meth])
    ax[0].set_title(t["pat"], loc="left", fontsize=8, fontweight="bold")
    style(ax[0], t["x_lung"])
    sizes = [("mic", t["small"]), ("mediu", t["medium"]), ("mare", t["large"])]
    base = [2, 1, 0]
    for (_, k4, lab, col, mk), off in zip(meth, (0.22, 0.0, -0.22)):
        vals = [(e4[s]["doza_0.1"][k4]["eroare_plaman_pct"], e4[s]["doza_0.1"][k4]["eroare_plaman_IC95"])
                for s, _ in sizes]
        dots(ax[1], [b + off for b in base], vals, col, mk, lab)
    ax[1].set_yticks(base, [s[1] for s in sizes])
    ax[1].set_title(t["ph"], loc="left", fontsize=8, fontweight="bold")
    style(ax[1], t["x_lung"])
    for a in ax:
        decimal_axis(a, t)
    h, lab = ax[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, lab, frameon=False, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    save(fig, out, "Fig2", tl_rect=(0, 0.08, 1, 1))


def fig3_dose(t, out):
    rows = [(t["d50"], cmp(P4 + ("comparatie_original_vs_doza_50.json",))),
            (t["d25"], cmp(P4 + ("comparatie_original_vs_doza_25.json",))),
            (t["d10a"], cmp(P4 + ("comparatie_original_vs_doza_10.json",))),
            (t["d10b"], cmp(P9 + ("comparatie_original_vs_E1_sino_d10_s2.json",))),
            (t["x092"], cmp(P9 + ("comparatie_original_vs_E5_sino_d10_x092.json",))),
            (t["x108"], cmp(P9 + ("comparatie_original_vs_E5_sino_d10_x108.json",))),
            (t["m40"], cmp(P9 + ("comparatie_original_vs_E9_sino_40mAs.json",))),
            (t["m20"], cmp(P9 + ("comparatie_original_vs_E9_sino_20mAs.json",)))]
    ys = [8.5, 7.5, 6.5, 5.5, 4, 3, 1.5, 0.5]
    cols = [BLUE] * 4 + [GRAY] * 2 + [ORANGE] * 2
    mks = ["o"] * 4 + ["^"] * 2 + ["s"] * 2
    fig, ax = plt.subplots(figsize=(W, 3.0))
    for y, (_, v), c, m in zip(ys, rows, cols, mks):
        dots(ax, [y], [v], c, m)
        ax.annotate(fmt(v[0], t), (v[1][0], y), xytext=(-4, 0), textcoords="offset points", ha="right",
                    va="center", color=INK2, fontsize=8)
    ax.set_yticks(ys, [r[0] for r in rows])
    for h in (4.75, 2.25):
        ax.axhline(h, color=GRID, lw=0.8)
    ax.set_xlim(-0.068, 0.006)
    style(ax, t["x_dose"])
    decimal_axis(ax, t)
    save(fig, out, "Fig3")


def fig4_core(t, out):
    a7 = J(*(P7 + ("a7", "a7_straturi_experimente.json")))["perechi"]
    rows = [("doza_10 -> E1_sino_d10_s2", t["e1"], GRAY, "o"),
            ("doza_10 -> E2_nps_d10", t["e2n"], ORANGE, "s"),
            ("doza_10 -> E2_alb_d10", t["e2w"], AQUA, "D"),
            ("E1_sino_d10_s2 -> E2R_nps_d10_s2", t["e2rn"], ORANGE, "s"),
            ("E1_sino_d10_s2 -> E2R_alb_d10_s2", t["e2rw"], AQUA, "D"),
            ("doza_10 -> E2L_nps_d10", t["e2ln"], ORANGE, "s"),
            ("doza_10 -> E2L_alb_d10", t["e2lw"], AQUA, "D"),
            ("doza_10 -> E2V_nps_d10", t["e2v"], ORANGE, "^")]
    ys = [8, 6.6, 5.9, 4.5, 3.8, 2.4, 1.7, 0.3]
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.7), sharey=True)
    for a, strat, title in ((ax[0], "toate", t["all"]), (ax[1], "zgomot 10% <=150 HU", t["le150"])):
        for y, (k, _, c, m) in zip(ys, rows):
            dots(a, [y], [(a7[k][strat]["delta"], a7[k][strat]["IC95"])], c, m)
        for h in (7.3, 5.2, 3.1, 1.0):
            a.axhline(h, color=GRID, lw=0.8)
        a.set_title(title, loc="left", fontsize=8, fontweight="bold")
        style(a, "")
        decimal_axis(a, t)
    ax[0].set_yticks(ys, [r[1] for r in rows])
    fig.supxlabel(t["x_core"], fontsize=8, y=0.02)
    fig.tight_layout()
    save(fig, out, "Fig4", tl_rect=(0, 0, 1, 1))


def fig5_strata(t, out):
    a6 = J(*(P7 + ("a6", "a6_straturi.json")))
    a7 = J(*(P7 + ("a7", "a7_straturi_experimente.json")))["perechi"]["original -> E9_sino_20mAs"]
    rows = [(t["bone"], a6["kernel"]["doza_10"]["BONE"], a7["kernel BONE"]),
            (t["other"], a6["kernel"]["doza_10"]["altele"], a7["kernel altele"]),
            (t["gt150"], a6["zgomot_simulat"]["doza_10"][">150 HU"], a7["zgomot 10% >150 HU"]),
            (t["le150s"], a6["zgomot_simulat"]["doza_10"]["<=150 HU"], a7["zgomot 10% <=150 HU"])]
    base = [3, 2, 1, 0]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    dots(ax, [b + 0.15 for b in base], [(r[1]["delta_CPM"], r[1]["IC95"]) for r in rows], BLUE, "o", t["l10"])
    dots(ax, [b - 0.15 for b in base], [(r[2]["delta"], r[2]["IC95"]) for r in rows], ORANGE, "s", t["l20"])
    ax.set_yticks(base, [r[0] for r in rows])
    ax.axhline(1.5, color=GRID, lw=0.8)
    style(ax, t["x_strata"])
    decimal_axis(ax, t)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    save(fig, out, "Fig5")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["ro", "en"], default="ro")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = T[a.lang]
    print(f"font: {SANS}")
    fig2_lung(t, a.out)
    fig3_dose(t, a.out)
    fig4_core(t, a.out)
    fig5_strata(t, a.out)
