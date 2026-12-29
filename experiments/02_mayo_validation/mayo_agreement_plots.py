#!/usr/bin/env python3
"""Two figures that answer ONE question: is the noise made by OUR simulator the same as the Mayo low-dose noise?

For every patient the Mayo set has the full-dose image and the 10 %-dose image (made by Mayo from the raw scanner
data, Yu et al. 2012). They are pixel-aligned, so
        noise_mayo = low_dose - full_dose          (what Mayo added)
        noise_ours = our_simulator(full_dose) - full_dose   (what we added, starting from the same image)
The two noise images are compared, patient by patient, on patients NOT used for calibration.

  Figure 1  grafic1_cat_zgomot.png        HOW MUCH noise
      left : noise level (sigma, soft tissue) per patient, Mayo vs ours, at 10 % dose; band = +-10 %
      right: error of our noise level at 50 %, 25 % and 10 % dose. At 10 % the reference is the Mayo image itself;
             at 50 % and 25 % it is the Mayo noise rescaled by sqrt((1/f - 1) / (1/0.1 - 1))  (Li et al. 2026,
             arXiv 2603.19651: quantum noise variance is proportional to 1/dose).
  Figure 2  grafic2_ce_fel_de_zgomot.png  WHAT KIND of noise (texture)
      left : noise power spectrum (NPS, AAPM TG-233, 64x64 ROIs), mean over patients, Mayo vs ours; white noise is
             drawn as the "wrong answer" for contrast
      right: NPS average frequency per patient, Mayo vs ours; band = +-5 %

The metrics are the two used in the literature to validate dose simulators: noise magnitude and NPS average
frequency (Alsaihati et al., Med Phys 2025; Yu et al. 2012; Won Kim & Kim 2014).

Usage (GPU):
  CUDA_VISIBLE_DEVICES=2 python mayo_agreement_plots.py --mayo <date/mayo_chest> --out rezultate_mayo
  python mayo_agreement_plots.py --out rezultate_mayo --doar-grafice            # redraw from the saved numbers
  python mayo_agreement_plots.py --out rezultate_mayo --doar-grafice --limba en  # English labels (paper)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOSE_MAYO = 0.1
DOSES = (0.5, 0.25, 0.1)
GRAY, BLUE, ORANGE, BAND = "#52514e", "#2a78d6", "#eb6834", "#e4e3df"

TXT = {
    "ro": {
        "f1a_title": "Cât zgomot, la 10 % din doză",
        "f1a_x": "zgomot adăugat de Mayo (HU)",
        "f1a_y": "zgomot adăugat de simulatorul nostru (HU)",
        "patient": "un pacient",
        "band10": "±10 %",
        "band5": "±5 %",
        "identical": "identic",
        "med_err": "eroare mediană",
        "within": "pacienți în",
        "f1b_title": "Eroarea nivelului de zgomot, pe doze",
        "f1b_y": "simulatorul nostru față de referință (%)",
        "ref_mayo": "față de\nimaginea Mayo",
        "ref_scaled": "față de zgomotul\nMayo rescalat",
        "median": "mediana",
        "f2a_title": "Ce fel de zgomot (textura), la 10 % din doză",
        "f2a_x": "frecvență spațială (1/mm)   ← zgomot grosier · zgomot fin →",
        "f2a_y": "spectrul de putere al zgomotului (normalizat)",
        "mayo": "Mayo 10 % (referință)",
        "ours": "simulatorul nostru",
        "white": "zgomot alb (exemplu greșit)",
        "spread": "între pacienți (10–90 %)",
        "f2b_title": "Frecvența medie a zgomotului, pe pacient",
        "f2b_x": "Mayo (1/mm)",
        "f2b_y": "simulatorul nostru (1/mm)",
        "sup1": "Graficul 1 · Același NIVEL de zgomot?   ({n} pacienți{which})",
        "sup2": "Graficul 2 · Aceeași TEXTURĂ de zgomot?   ({n} pacienți{which})",
        "which": {"validare": " nefolosiți la reglare", "calibrare": " de reglare", "toti": ""},
    },
    "en": {
        "f1a_title": "Noise level at 10 % dose",
        "f1a_x": "added noise, Mayo (HU)",
        "f1a_y": "added noise, our simulator (HU)",
        "patient": "patient",
        "band10": "±10 %",
        "band5": "±5 %",
        "identical": "identity",
        "med_err": "median error",
        "within": "patients within",
        "f1b_title": "Noise-level error by dose",
        "f1b_y": "our simulator vs reference (%)",
        "ref_mayo": "vs the\nMayo image",
        "ref_scaled": "vs rescaled\nMayo noise",
        "median": "median",
        "f2a_title": "Noise texture at 10 % dose",
        "f2a_x": "spatial frequency (1/mm)",
        "f2a_y": "normalised noise power spectrum",
        "mayo": "Mayo 10 % (reference)",
        "ours": "our simulator",
        "white": "white noise (negative control)",
        "spread": "across patients (10–90 %)",
        "f2b_title": "NPS average frequency per patient",
        "f2b_x": "Mayo (1/mm)",
        "f2b_y": "our simulator (1/mm)",
        "sup1": "Figure 1 · Same noise LEVEL?   ({n} {which}patients)",
        "sup2": "Figure 2 · Same noise TEXTURE?   ({n} {which}patients)",
        "which": {"validare": "held-out ", "calibrare": "calibration ", "toti": ""},
    },
}


def scale_to_dose(frac):
    """Factor that turns the Mayo 10 % noise image into the noise of dose fraction `frac` (variance ~ 1/dose)."""
    return math.sqrt((1.0 / frac - 1.0) / (1.0 / DOSE_MAYO - 1.0))


def pct(a, b):
    return 100.0 * (a / b - 1.0)


# ------------------------------------------------------------------------------------------------
def compute(a, cfg, cfg_path):
    import torch
    sys.path.insert(0, os.path.join(HERE, "..", "..", "simulator"))
    from noise_simulator import SIMULATOR_VERSION, NoiseSimulator, merge_config, stable_seed
    from compare_with_mayo import Patient, split_patients

    pats, calib_ids, valid_ids = split_patients(a.mayo)
    ids = {"validare": valid_ids, "calibrare": calib_ids, "toti": pats}[a.set]
    if a.limit:
        ids = ids[: a.limit]
    if not ids:
        sys.exit(f"no patient in {a.mayo} (expected <patient>/full_dose and <patient>/low_dose with the .done file)")
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    print(f"Simulator {SIMULATOR_VERSION} | set '{a.set}': {len(ids)} patients | config: {cfg_path or 'DEFAULT (uncalibrated)'}")
    rows = []
    for i, pid in enumerate(ids, 1):
        t0 = time.time()
        try:
            p = Patient(a.mayo, pid, a.nz)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}/{len(ids)}] {pid}: SKIPPED ({e})")
            continue
        ref = p.m_mayo
        row = {"patient": pid, "kernel": p.tags.get("kernel", "?"), "slice_mm": p.tags.get("slice_thickness_mm", "?"),
               "pixel_mm": float(p.sp[0]), "alignment": p.align, "nps_f": ref["nps_f"], "nps_mayo": ref["nps"],
               "sigma_mayo": ref["sigma_tissue"], "sigma_lung_mayo": ref["sigma_lung"],
               "fmean_mayo": ref["f_mean"], "fmed_mayo": ref["f_med"], "sigma_ours": {}, "sigma_ref": {}}
        # project and calibrate once (filter choice + I0 per slice, from the full-dose image only), then one noise
        # realisation per dose
        sinos, calib = sim.project_volume(p.full, p.sp[0], p.sp[1], log=lambda *_: None)
        for frac in DOSES:
            img = sim.add_noise(p.full, sinos, calib["I0"], frac, p.sp[0], p.sp[1], stable_seed(pid, "grafice", frac))
            m = p.m(img)
            row["sigma_ours"][str(frac)] = m["sigma_tissue"]
            row["sigma_ref"][str(frac)] = ref["sigma_tissue"] * scale_to_dose(frac)
            if frac == DOSE_MAYO:
                row.update({"nps_ours": m["nps"], "fmean_ours": m["f_mean"], "fmed_ours": m["f_med"],
                            "sigma_lung_ours": m["sigma_lung"],
                            "anisotropy_mayo": ref["anisotropy"], "anisotropy_ours": m["anisotropy"],
                            "profile_mayo": ref["radial_sigma"], "profile_ours": m["radial_sigma"],
                            "bias_tissue_hu": m["bias_tissue"] - ref["bias_tissue"],
                            "bias_lung_hu": m["bias_lung"] - ref["bias_lung"],
                            "filter": calib["filter"]["chosen"]})
            del img
        w = sim.add_noise_image_domain(p.full, DOSE_MAYO, p.sp[0], p.sp[1], stable_seed(pid, "grafice-alb"), "white")
        row["nps_white"] = p.m(w)["nps"]
        del w, p, sinos
        torch.cuda.empty_cache()
        rows.append(row)
        k = str(DOSE_MAYO)
        print(f"  [{i}/{len(ids)}] {pid}: Mayo noise {row['sigma_mayo']:.1f} HU, ours {row['sigma_ours'][k]:.1f} HU "
              f"({pct(row['sigma_ours'][k], row['sigma_mayo']):+.1f} %) | mean frequency {row['fmean_mayo']:.3f} vs "
              f"{row['fmean_ours']:.3f} /mm ({pct(row['fmean_ours'], row['fmean_mayo']):+.1f} %) | "
              f"filtru {row['filter']} | {time.time() - t0:.0f} s", flush=True)
    if not rows:
        sys.exit("no patient could be processed")
    return {"version": SIMULATOR_VERSION, "set": a.set, "config_path": cfg_path, "slices_per_patient": a.nz,
            "dose_mayo": DOSE_MAYO, "patients": rows}


# ------------------------------------------------------------------------------------------------
def pad(curves):
    """Curves of different length (pixel size differs between patients, the bin width does not) -> (N, nmax), NaN."""
    n = max(len(c) for c in curves)
    out = np.full((len(curves), n), np.nan)
    for i, c in enumerate(curves):
        out[i, : len(c)] = np.asarray(c, dtype=float)
    return out


def agreement(err_pct, margin, n_boot=10000, seed=0):
    """Agreement statistics for per-patient % errors (simulated vs reference), as reported in 2025-2026 validation
    papers: median with 95 % bootstrap CI (10,000 resamples), Bland-Altman on the log ratio (bias and 95 % limits
    of agreement, back-transformed to %), and an equivalence test (TOST, alpha 0.05): equivalent if the 90 % CI of
    the mean log ratio lies inside +-margin %."""
    e = np.asarray(err_pct, dtype=float)
    e = e[np.isfinite(e)]
    if e.size < 3:
        return {"n": int(e.size)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, e.size, size=(n_boot, e.size))
    meds = np.median(e[idx], axis=1)
    lr = np.log1p(e / 100.0)
    means = lr[idx].mean(axis=1)
    bias, sd = float(lr.mean()), float(lr.std(ddof=1))
    to_pct = lambda x: float(100.0 * (math.exp(x) - 1.0))  # noqa: E731
    lo90, hi90 = np.percentile(means, [5, 95])
    m = math.log1p(margin / 100.0)
    return {"n": int(e.size), "median_pct": float(np.median(e)),
            "median_ci95_pct": [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
            "bland_altman_bias_pct": to_pct(bias),
            "bland_altman_loa95_pct": [to_pct(bias - 1.96 * sd), to_pct(bias + 1.96 * sd)],
            "tost_margin_pct": margin, "tost_ci90_mean_pct": [to_pct(lo90), to_pct(hi90)],
            "tost_equivalent": bool(lo90 > -m and hi90 < m)}


def summarise(data):
    rows = data["patients"]
    k10 = str(DOSE_MAYO)
    err = {str(f): np.array([pct(r["sigma_ours"][str(f)], r["sigma_ref"][str(f)]) for r in rows]) for f in DOSES}
    e_fmean = np.array([pct(r["fmean_ours"], r["fmean_mayo"]) for r in rows])
    e_fmed = np.array([pct(r["fmed_ours"], r["fmed_mayo"]) for r in rows])
    corr = []
    for r in rows:
        x, y = np.asarray(r["nps_mayo"], float), np.asarray(r["nps_ours"], float)
        ok = np.isfinite(x) & np.isfinite(y)
        corr.append(float(np.corrcoef(x[ok], y[ok])[0, 1]))
    med = lambda v: float(np.nanmedian(v))  # noqa: E731
    s = {"n_patients": len(rows),
         "noise_level_err_pct_median": {k: med(v) for k, v in err.items()},
         "noise_level_abs_err_pct_median": {k: med(np.abs(v)) for k, v in err.items()},
         "noise_level_share_within_10pct": {k: float(np.mean(np.abs(v) <= 10.0)) for k, v in err.items()},
         "nps_fmean_err_pct_median": med(e_fmean), "nps_fmean_abs_err_pct_median": med(np.abs(e_fmean)),
         "nps_fmed_err_pct_median": med(e_fmed), "nps_fmed_abs_err_pct_median": med(np.abs(e_fmed)),
         "nps_fmean_share_within_5pct": float(np.mean(np.abs(e_fmean) <= 5.0)),
         "nps_curve_correlation_median": med(corr),
         "brightness_diff_tissue_hu_median": med([r["bias_tissue_hu"] for r in rows]),
         "brightness_diff_lung_hu_median": med([r["bias_lung_hu"] for r in rows])}
    if all("anisotropy_ours" in r for r in rows):  # v2: direction of the noise and centre-to-edge profile
        def profile_rms_pct(o, ref):  # same as compare_with_mayo.profile_rms_pct (no torch needed here)
            x, y = np.asarray(o, float), np.asarray(ref, float)
            ok = (x > 0) & (y > 0)
            return float(100.0 * np.sqrt(np.mean((x[ok] / x[ok].mean() - y[ok] / y[ok].mean()) ** 2))) \
                if ok.sum() >= 3 else float("nan")
        s["anisotropy_err_pct_median"] = med([pct(r["anisotropy_ours"], r["anisotropy_mayo"]) for r in rows])
        s["anisotropy_mayo_median"] = med([r["anisotropy_mayo"] for r in rows])
        s["profile_shape_rms_pct_median"] = med([profile_rms_pct(r["profile_ours"], r["profile_mayo"]) for r in rows])
    s["agreement_noise_level_10pct"] = agreement(err[k10], 10.0)
    s["agreement_nps_fmean"] = agreement(e_fmean, 5.0)
    s["agreement_nps_fmed"] = agreement(e_fmed, 5.0)
    s["note_50_25"] = ("at 50 % and 25 % the reference is the Mayo noise rescaled with the quantum-only rule (Li et al. "
                       "2026); with electronic noise present this rule overstates the noise at these doses, so a "
                       "small negative error there is expected and is not part of the verdict")
    s["verdict"] = {
        "1_acelasi_nivel_de_zgomot (eroare mediana <= 10 % la 10 %)": s["noise_level_abs_err_pct_median"][k10] <= 10.0,
        "2_aceeasi_textura (frecventa medie si mediana NPS, eroare mediana <= 5 %)":
            s["nps_fmean_abs_err_pct_median"] <= 5.0 and s["nps_fmed_abs_err_pct_median"] <= 5.0,
        "3_aceeasi_luminozitate (diferenta mediana <= 5 HU, tesut si plaman)":
            abs(s["brightness_diff_tissue_hu_median"]) <= 5.0 and abs(s["brightness_diff_lung_hu_median"]) <= 5.0,
    }
    return s, err, e_fmean


def draw(data, out, lang):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = TXT[lang]
    rows = data["patients"]
    n = len(rows)
    s, err, e_fmean = summarise(data)
    k10 = str(DOSE_MAYO)
    which = T["which"].get(data.get("set", "toti"), "")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold"})

    def clean(ax):
        ax.spines[["top", "right"]].set_visible(False)

    def identity_panel(ax, x, y, tol, band_label, title, xl, yl, note):
        ok = np.isfinite(x) & np.isfinite(y)  # a patient with a missing value (NaN) is left out of the plot
        x, y = x[ok], y[ok]
        lo = 0.0 if tol == 0.10 else float(min(x.min(), y.min())) * 0.85
        hi = float(max(x.max(), y.max())) * 1.12
        lim = [lo, hi]
        ax.fill_between(lim, [v * (1 - tol) for v in lim], [v * (1 + tol) for v in lim], color=BAND, label=band_label)
        ax.plot(lim, lim, color=GRAY, lw=1, label=T["identical"])
        ax.scatter(x, y, s=46, color=BLUE, edgecolor="white", linewidth=1, zorder=3, label=T["patient"])
        ax.set(xlim=lim, ylim=lim, xlabel=xl, ylabel=yl, title=title)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(frameon=False, loc="upper left")
        ax.text(0.97, 0.05, note, transform=ax.transAxes, ha="right", va="bottom", color=GRAY)
        clean(ax)

    # ---------------- Figure 1: how much noise ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4))
    sm = np.array([r["sigma_mayo"] for r in rows])
    so = np.array([r["sigma_ours"][k10] for r in rows])
    inside = int(np.sum(np.abs(err[k10]) <= 10.0))
    identity_panel(ax[0], sm, so, 0.10, T["band10"], T["f1a_title"], T["f1a_x"], T["f1a_y"],
                   f"{T['med_err']} {s['noise_level_err_pct_median'][k10]:+.1f} %\n{inside}/{n} {T['within']} ±10 %")
    rng = np.random.default_rng(0)
    ax[1].axhspan(-10, 10, color=BAND, label=T["band10"])
    ax[1].axhline(0, color=GRAY, lw=1)
    for j, f in enumerate(DOSES):
        v = err[str(f)]
        ax[1].scatter(j + rng.uniform(-0.16, 0.16, v.size), v, s=34, color=BLUE, edgecolor="white", linewidth=0.8,
                      zorder=3, label=T["patient"] if j == 0 else None)
        m = float(np.nanmedian(v))
        ax[1].plot([j - 0.28, j + 0.28], [m, m], color=ORANGE, lw=2.5, zorder=4, label=T["median"] if j == 0 else None)
    ymax = max(20.0, float(np.nanmax([np.nanmax(np.abs(v)) for v in err.values()])) * 1.25)
    for j, f in enumerate(DOSES):
        ax[1].text(j, -0.9 * ymax, f"{T['median']} {float(np.nanmedian(err[str(f)])):+.1f} %", ha="center", color=ORANGE,
                   fontweight="bold")
    ax[1].set(xlim=(-0.6, len(DOSES) - 0.3), ylim=(-ymax, ymax), ylabel=T["f1b_y"], title=T["f1b_title"])
    ax[1].set_xticks(range(len(DOSES)), [f"{int(round(f * 100))} %\n{T['ref_mayo'] if f == DOSE_MAYO else T['ref_scaled']}"
                                         for f in DOSES])
    ax[1].legend(frameon=False, loc="upper left", ncol=3)
    clean(ax[1])
    fig.suptitle(T["sup1"].format(n=n, which=which),fontsize=13.5, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p1 = os.path.join(out, "grafic1_cat_zgomot.png")
    fig.savefig(p1, dpi=160)
    plt.close(fig)

    # ---------------- Figure 2: what kind of noise ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4))
    f_axis = np.asarray(max((r["nps_f"] for r in rows), key=len), dtype=float)
    df = f_axis[1] - f_axis[0]
    curves = {}
    for key in ("nps_mayo", "nps_ours", "nps_white"):
        c = pad([r[key] for r in rows])
        curves[key] = c / (np.nansum(c, axis=1, keepdims=True) * df)  # each patient: area 1 -> shape only
    enough = np.sum(np.isfinite(curves["nps_mayo"]), axis=0) >= max(1, math.ceil(0.8 * n))
    last = int(np.max(np.nonzero(enough)[0])) + 1
    f = f_axis[:last]
    for key, lab, col, ls, band in (("nps_mayo", T["mayo"], GRAY, "-", True), ("nps_ours", T["ours"], BLUE, "--", True),
                                    ("nps_white", T["white"], ORANGE, ":", False)):
        c = curves[key][:, :last]
        if band and n >= 3:
            ax[0].fill_between(f, np.nanpercentile(c, 10, axis=0), np.nanpercentile(c, 90, axis=0), color=col,
                               alpha=0.16, lw=0, label=T["spread"] if key == "nps_mayo" else None)
        ax[0].plot(f, np.nanmean(c, axis=0), color=col, lw=2.2, ls=ls, label=lab)
    peak = max(float(np.nanmax(np.nanpercentile(curves[k][:, :last], 90, axis=0))) for k in ("nps_mayo", "nps_ours"))
    ax[0].set(xlim=(0, float(f[-1])), ylim=(0, 1.7 * peak), xlabel=T["f2a_x"], ylabel=T["f2a_y"], title=T["f2a_title"])
    ax[0].legend(frameon=False, loc="upper right")
    ax[0].text(0.97, 0.05, f"corr. {s['nps_curve_correlation_median']:.3f}", transform=ax[0].transAxes, ha="right",
               color=GRAY)
    clean(ax[0])
    fm = np.array([r["fmean_mayo"] for r in rows])
    fo = np.array([r["fmean_ours"] for r in rows])
    inside = int(np.sum(np.abs(e_fmean) <= 5.0))
    identity_panel(ax[1], fm, fo, 0.05, T["band5"], T["f2b_title"], T["f2b_x"], T["f2b_y"],
                   f"{T['med_err']} {s['nps_fmean_err_pct_median']:+.1f} %\n{inside}/{n} {T['within']} ±5 %")
    fig.suptitle(T["sup2"].format(n=n, which=which),fontsize=13.5, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p2 = os.path.join(out, "grafic2_ce_fel_de_zgomot.png")
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    return s, p1, p2


def report(s, out, p1, p2):
    with open(os.path.join(out, "rezumat_grafice.json"), "w") as fh:
        json.dump(s, fh, indent=1)
    k = s["noise_level_err_pct_median"]
    print(f"\nSUMMARY ({s['n_patients']} patients)")
    print("  noise level, median error:  " + " | ".join(f"{int(round(float(f) * 100))} %: {v:+.1f} %" for f, v in k.items()))
    print(f"  texture: mean frequency {s['nps_fmean_err_pct_median']:+.1f} %, median frequency "
          f"{s['nps_fmed_err_pct_median']:+.1f} %, NPS curve correlation {s['nps_curve_correlation_median']:.3f}")
    print(f"  brightness: tissue {s['brightness_diff_tissue_hu_median']:+.1f} HU, lung "
          f"{s['brightness_diff_lung_hu_median']:+.1f} HU")
    if "anisotropy_err_pct_median" in s:
        print(f"  noise direction (anisotropy, Mayo {s['anisotropy_mayo_median']:.2f}): error "
              f"{s['anisotropy_err_pct_median']:+.1f} % | centre->edge profile shape: "
              f"{s['profile_shape_rms_pct_median']:.1f} %")
    for key, lab in (("agreement_noise_level_10pct", "noise level 10 %"), ("agreement_nps_fmean", "NPS mean frequency"),
                     ("agreement_nps_fmed", "NPS median frequency")):
        g = s[key]
        if g.get("n", 0) >= 3:
            print(f"  {lab}: median {g['median_pct']:+.1f} % [95% CI {g['median_ci95_pct'][0]:+.1f}; "
                  f"{g['median_ci95_pct'][1]:+.1f}] | Bland-Altman {g['bland_altman_bias_pct']:+.1f} % "
                  f"(limits {g['bland_altman_loa95_pct'][0]:+.1f}; {g['bland_altman_loa95_pct'][1]:+.1f}) | "
                  f"equivalent within +-{g['tost_margin_pct']:g} % (TOST): {'YES' if g['tost_equivalent'] else 'NO'}")
    print("VERDICT (our noise = Mayo noise?):")
    for name, ok in s["verdict"].items():
        print(f"  {'YES' if ok else 'NO '} {name}")
    print(f"Plots: {p1}\n       {p2}")
    print("How to read: Plot 1 - points on the diagonal, inside the grey band (same noise level).\n"
          "             Plot 2 - the blue line on top of the grey one (same texture);\n"
          "             the orange line shows a wrong (white) noise.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", help="folder made by download_mayo.py")
    ap.add_argument("--out", default="rezultate_mayo", help="same folder as for compare_with_mayo.py")
    ap.add_argument("--config", help="default: <out>/calibrare/config_calibrat_mayo.json")
    ap.add_argument("--set", choices=["validare", "calibrare", "toti"], default="validare",
                    help="validare = patients not used for calibration (default)")
    ap.add_argument("--nz", type=int, default=48, help="central slices per patient")
    ap.add_argument("--limit", type=int, default=0, help="only the first N patients (quick test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limba", choices=["ro", "en"], default="ro", help="label language (en for the paper)")
    ap.add_argument("--doar-grafice", action="store_true", help="redraw the plots from date_grafice.json, no GPU")
    a = ap.parse_args()

    out = os.path.join(a.out, "grafice")
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, "date_grafice.json")
    if a.doar_grafice:
        if not os.path.exists(cache):
            sys.exit(f"{cache} does not exist: run first without --doar-grafice")
        data = json.load(open(cache))
    else:
        if not a.mayo:
            sys.exit("missing --mayo <Mayo data folder>")
        cfg_path = a.config or os.path.join(a.out, "calibrare", "config_calibrat_mayo.json")
        cfg = None
        if os.path.exists(cfg_path):
            cfg = json.load(open(cfg_path))
            cfg.pop("_calibration_info", None)
        else:
            print(f"WARNING: {cfg_path} does not exist -> using the default, UNcalibrated settings. "
                  f"Run compare_with_mayo.py --mode calibrare first.")
            cfg_path = None
        t0 = time.time()
        data = compute(a, cfg, cfg_path)
        with open(cache, "w") as fh:
            json.dump(data, fh, default=float)
        print(f"Date salvate: {cache}  ({(time.time() - t0) / 60:.1f} min)")
    s, p1, p2 = draw(data, out, a.limba)
    report(s, out, p1, p2)


if __name__ == "__main__":
    main()
