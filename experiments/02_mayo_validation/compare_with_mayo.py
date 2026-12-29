#!/usr/bin/env python3
"""Calibrate and validate the noise simulator against the Mayo LDCT chest pairs (Siemens, 10 % dose).

Mayo provides, for the same patient, the full-dose image and a 10 %-dose image made by Mayo's validated
projection-domain tool (Yu et al. 2012). The two are pixel-aligned, so  D_mayo = low - full  is pure added noise.
We run OUR simulator on the full-dose image at f = 0.1 and compare  D_ours = ours - full  with D_mayo
(report section 6, validation step 3: "our image-only method vs the validated projection method, same patients").

Patients are split ONCE, deterministically (sorted IDs): every 5th -> calibration (10), the rest -> validation (40).

  --mode calibration : on the calibration patients, with the production setting (noise texture copied from each
                     scan, filter "scan"), in three stages (v2):
                       A. bowtie x angular tube-current modulation: NPS frequencies, centre-to-edge profile shape,
                          noise anisotropy (Mayo's tool uses the recorded per-view mA, Moen et al. 2021);
                       B. electronic noise variance: I0 comes from the full-dose noise, the noise still missing at
                          10 % is electronic (Moen et al. 2021: +16.1 % over quantum-only on Mayo chest);
                       C. noise in the line integrals (Yu 2012) or in the counts (Zeng 2015);
                     then the slice-to-slice correlation.
                     Optional --filter-grid also scores the analytic filters (information only).
                     Writes  calibration/config_calibrated_mayo.json  and  calibration/grid_calibration.csv
  --mode validation  : on the held-out patients, with the calibrated config, the 3 checks of the plan:
                       1. noise level  (sigma in soft tissue)               pass: |median signed error| <= 10 %
                       2. texture      (NPS f_med and f_mean, TG-233 ROIs)  pass: |median signed error| <= 5 %
                       3. brightness   (mean HU shift, tissue and lung)     pass: |median difference| <= 5 HU
                     (Note 25.11.2026: the code has always used the absolute value of the SIGNED median; an earlier
                     version of this docstring said "median |error|". Both pass at 10 % dose: 7.7 % and 9.1 %.
                     These are AGGREGATE criteria; per-patient Bland-Altman limits are reported separately.)
                     The same metrics are reported for the two comparators (image-domain NPS noise and white
                     noise), so the paper can show how much the noise model matters.
                     Also writes example images of one patient at 50 %, 25 % and 10 % dose.

A central block of contiguous slices per patient is used (default 48).

Usage (GPU):
  CUDA_VISIBLE_DEVICES=2 python compare_with_mayo.py --mode calibration --mayo <data/mayo_chest> --out results_mayo
  CUDA_VISIBLE_DEVICES=2 python compare_with_mayo.py --mode validation  --mayo <data/mayo_chest> --out results_mayo \
        --config results_mayo/calibration/config_calibrated_mayo.json
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "simulator"))
from noise_simulator import (SIMULATOR_VERSION, NoiseSimulator, _gauss_kernel, highpass, merge_config,  # noqa: E402
                              nps_anisotropy, nps_rois, stable_seed, tissue_mask)

try:
    import SimpleITK as sitk
except ImportError:
    sys.exit("SimpleITK is missing: pip install SimpleITK")

TAGS = {"kernel": "0018|1210", "slice_thickness_mm": "0018|0050", "kvp": "0018|0060", "exposure_mAs": "0018|1152",
        "tube_current_mA": "0018|1151", "ctdivol_mGy": "0018|9345", "model": "0008|1090"}
BOWTIE_GRID = [1.5, 3.0, 4.5, 6.0, 8.0]
TCM_GRID = [0.0, 0.25, 0.5, 0.75]  # angular tube-current modulation strength (0.5 = mA ~ sqrt(attenuation))
SE2_GRID = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0]  # counts^2
PRODUCTION_FILTER = "scan"  # noise texture copied from each scan (see noise_simulator.NoiseSimulator.fit_texture)
FIXED_FILTERS = [("ramp_boost", 4.0), ("ramp_boost", 2.0), ("ramp_boost", 1.0), ("ramp", 1.0), ("shepp", 1.0), ("hamming", 1.0), ("hann", 1.0), ("hann", 0.8), ("cosine", 1.0)]
DOSE_MAYO = 0.1


# ------------------------------------------------------------------------------------------------
def read_dicom(folder):
    r = sitk.ImageSeriesReader()
    ids = r.GetGDCMSeriesIDs(folder)
    if not ids:
        raise FileNotFoundError(folder)
    r.SetFileNames(r.GetGDCMSeriesFileNames(folder, ids[0]))
    r.MetaDataDictionaryArrayUpdateOn()
    r.LoadPrivateTagsOn()
    img = r.Execute()
    tags = {k: r.GetMetaData(0, t).strip() for k, t in TAGS.items() if r.HasMetaDataKey(0, t)}
    return sitk.GetArrayFromImage(img).astype(np.float32), img.GetSpacing(), tags


def split_patients(mayo):
    pats = sorted(p for p in os.listdir(mayo)
                  if os.path.exists(os.path.join(mayo, p, "full_dose", ".done"))
                  and os.path.exists(os.path.join(mayo, p, "low_dose", ".done")))
    calib = pats[::5]
    return pats, calib, [p for p in pats if p not in calib]


def masks(full):
    """Regions for the metrics, defined on a lightly smoothed copy of the full-dose image (Gaussian, 2 px). On the
    raw image the noise itself pushes pixels out of the HU window, and after erosion only the quietest corners are
    left (with ~70 HU of noise almost no soft tissue survives), so the result would not describe the whole organ."""
    t = torch.from_numpy(np.ascontiguousarray(full))
    s = torch.cat([t[i: i + 16] - highpass(t[i: i + 16], 2.0) for i in range(0, t.shape[0], 16)])
    tissue = tissue_mask(s, -150.0, 150.0, 4).numpy()
    lung = tissue_mask(s, -950.0, -600.0, 3).numpy()
    body = s.numpy() > -500.0
    body_in = tissue_mask(s, -500.0, 3000.0, 6).numpy() | lung  # inside the patient, away from the skin
    return tissue, lung, body, body_in


def metrics(D, mk, px, py, corners=None):
    """D (Z,H,W) added-noise image. Noise level, bias, TG-233 NPS, radial profile, z correlation."""
    tissue, lung, body, body_in = mk
    Z, H, W = D.shape
    st = [D[z][tissue[z]].std() for z in range(Z) if tissue[z].sum() > 400]
    sl = [D[z][lung[z]].std() for z in range(Z) if lung[z].sum() > 400]
    m = {"sigma_tissue": float(np.median(st)) if st else float("nan"),
         "sigma_lung": float(np.median(sl)) if sl else float("nan"),
         "bias_tissue": float(np.mean(D[tissue])) if tissue.any() else float("nan"),
         "bias_lung": float(np.mean(D[lung])) if lung.any() else float("nan")}
    r = nps_rois(D, body_in, px, py, roi=64, corners=corners)
    if r["n_rois"] == 0:
        r = {"f": np.full(1, np.nan), "nps": np.full(1, np.nan), "n_rois": 0, "f_peak": np.nan, "f_med": np.nan,
             "f_mean": np.nan, "corners": []}
    m.update({"nps_f": r["f"].tolist(), "nps": r["nps"].tolist(), "nps_rois": r["n_rois"],
              "f_peak": r["f_peak"], "f_med": r["f_med"], "f_mean": r["f_mean"],
              "anisotropy": nps_anisotropy(r["nps2d"], px, py) if r["n_rois"] else float("nan")})
    m["_corners"] = r["corners"]
    prof, cnt = np.zeros(5), np.zeros(5)
    Yg, Xg = np.ogrid[:H, :W]
    for z in range(Z):
        b = body[z]
        if b.sum() < 2000:
            continue
        yy, xx = np.nonzero(b)
        rr = np.hypot(Yg - yy.mean(), Xg - xx.mean()) / math.sqrt(b.sum() / math.pi)
        for i in range(5):
            ring = b & (rr >= i * 0.2) & (rr < (i + 1) * 0.2)
            if ring.sum() > 200:
                prof[i] += D[z][ring].var()
                cnt[i] += 1
    prof = np.sqrt(prof / np.maximum(cnt, 1))
    m["radial_sigma"] = prof.tolist()
    m["edge_to_centre"] = float(prof[4] / prof[0]) if prof[0] > 0 else float("nan")
    zc = [np.corrcoef(D[z][body[z] & body[z + 1]], D[z + 1][body[z] & body[z + 1]])[0, 1]
          for z in range(Z - 1) if (body[z] & body[z + 1]).sum() > 2000]
    m["z_corr_adjacent"] = float(np.median(zc)) if zc else float("nan")
    return m


def profile_rms_pct(o, ref):
    """RMS difference (%) between the SHAPES (each divided by its mean) of the centre-to-edge noise profiles."""
    a, b = np.asarray(o, float), np.asarray(ref, float)
    ok = (a > 0) & (b > 0)
    if ok.sum() < 3:
        return float("nan")
    return float(100.0 * np.sqrt(np.mean((a[ok] / a[ok].mean() - b[ok] / b[ok].mean()) ** 2)))


def compare(o, ref):
    pct = lambda a, b: 100.0 * (a / b - 1.0)  # noqa: E731
    return {"sigma_err_pct": pct(o["sigma_tissue"], ref["sigma_tissue"]),
            "profile_rms_pct": profile_rms_pct(o["radial_sigma"], ref["radial_sigma"]),
            "anisotropy_err_pct": pct(o["anisotropy"], ref["anisotropy"]),
            "sigma_lung_err_pct": pct(o["sigma_lung"], ref["sigma_lung"]),
            "fmed_err_pct": pct(o["f_med"], ref["f_med"]),
            "fmean_err_pct": pct(o["f_mean"], ref["f_mean"]),
            "fpeak_err_pct": pct(o["f_peak"], ref["f_peak"]),
            "edge_centre_err_pct": pct(o["edge_to_centre"], ref["edge_to_centre"]),
            "zcorr_diff": o["z_corr_adjacent"] - ref["z_corr_adjacent"],
            "bias_diff_tissue_hu": o["bias_tissue"] - ref["bias_tissue"],
            "bias_diff_lung_hu": o["bias_lung"] - ref["bias_lung"]}


def alignment_check(D, full, body):
    """|corr| between the Mayo noise image and anatomical edges: ~0 if full/low are pixel-aligned."""
    gy, gx = np.gradient(full, axis=(1, 2))
    return float(abs(np.corrcoef(np.abs(D[body]), np.hypot(gx, gy)[body])[0, 1]))


def zcorr_of_sigma(s):
    if s <= 0:
        return 0.0
    k = _gauss_kernel(s, "cpu").numpy()
    return float((k[:-1] * k[1:]).sum() / (k ** 2).sum())


def sigma_for_zcorr(target):
    if not np.isfinite(target) or target <= 0.02:
        return 0.0
    lo, hi = 0.05, 5.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if zcorr_of_sigma(mid) < target else (lo, mid)
    return round(0.5 * (lo + hi), 3)


def strip(m):
    return {k: v for k, v in m.items() if k not in ("nps_f", "nps", "_corners")}


class Patient:
    def __init__(self, mayo, pid, nz):
        full, sp, tags = read_dicom(os.path.join(mayo, pid, "full_dose"))
        low, sp2, _ = read_dicom(os.path.join(mayo, pid, "low_dose"))
        if full.shape != low.shape or np.max(np.abs(np.subtract(sp, sp2))) > 1e-3:
            raise ValueError(f"{pid}: full/low geometry differs {full.shape} vs {low.shape}")
        Z = full.shape[0]
        self.z0 = max(0, Z // 2 - nz // 2)
        self.pid, self.sp, self.tags, self.n_total = pid, sp, tags, Z
        self.full = np.ascontiguousarray(full[self.z0: self.z0 + nz])
        self.D_mayo = low[self.z0: self.z0 + nz] - self.full
        self.mk = masks(self.full)
        self.m_mayo = metrics(self.D_mayo, self.mk, sp[0], sp[1])
        self.corners = self.m_mayo["_corners"]
        self.align = alignment_check(self.D_mayo, self.full, self.mk[2])
        self.sinos = None

    def ours(self, sim, frac, seed):
        sinos, calib = sim.project_volume(self.full, self.sp[0], self.sp[1], log=lambda *_: None, sinos=self.sinos)
        self.sinos = sinos
        return sim.add_noise(self.full, sinos, calib["I0"], frac, self.sp[0], self.sp[1], seed), calib

    def m(self, img):
        return metrics(img - self.full, self.mk, self.sp[0], self.sp[1], corners=self.corners)


def load_patients(a, ids):
    pts = []
    for pid in ids:
        t0 = time.time()
        try:
            p = Patient(a.mayo, pid, a.nz)
        except Exception as e:  # noqa: BLE001
            print(f"  {pid}: SKIPPED ({e})")
            continue
        pts.append(p)
        mm = p.m_mayo
        print(f"  {pid}: Mayo added noise {mm['sigma_tissue']:.1f} HU, f_med {mm['f_med']:.3f}/mm "
              f"({mm['nps_rois']} ROIs), z-corr {mm['z_corr_adjacent']:.2f}, alignment {p.align:.3f}, "
              f"{p.tags.get('kernel', '?')}, {p.tags.get('slice_thickness_mm', '?')} mm ({time.time() - t0:.0f} s)")
    return pts


# ------------------------------------------------------------------------------------------------
def run_calibration(a, base_cfg, ids):
    out = os.path.join(a.out, "calibration")
    os.makedirs(out, exist_ok=True)
    print(f"Calibration patients ({len(ids)}): {ids}")
    pts = load_patients(a, ids)
    # step 1 (check of the texture estimate): how far is the NPS frequency estimated from the patient image
    # (adjacent-slice differences in soft tissue) from the true noise? On Mayo the pure noise is known (D_mayo);
    # it is measured on the SAME slices and ROIs. The ratio is stored as nps.freq_correction, which only the
    # optional "auto" filter uses; the production "scan" texture does not need it.
    sim0 = NoiseSimulator(merge_config(base_cfg), device=a.device)
    ratios = []
    for p in pts:
        est = sim0.measure_scan_nps(p.full, p.sp[0], p.sp[1])
        if est["nps"] is None:
            print(f"  {p.pid}: too few soft-tissue ROIs for the NPS estimate")
            continue
        mz = nps_rois(p.D_mayo[est["zsel"]], None, p.sp[0], p.sp[1], roi=est["roi"], detrend=True,
                      corners=est["corners"])
        rm, rn = mz["f_med"] / est["nps"]["f_med"], mz["f_mean"] / est["nps"]["f_mean"]
        ratios.append(0.5 * (rm + rn))
        if p.sinos is None:
            p.sinos = sim0.forward_volume(p.full, p.sp[0], p.sp[1], log=lambda *_: None)
        H, W = p.full.shape[1:]
        diag = {f"{n}/{c}": sim0.ref_nps(p.sinos, est, H, W, p.sp[0], p.sp[1], n, c)["f_med"]
                for n, c in (("ramp", 1.0), ("shepp", 1.0), ("hann", 1.0), ("ramp_boost", 2.0))}
        print(f"  {p.pid}: f_med on the same {est['nps']['n_rois']} soft-tissue ROIs (32x32): image estimate "
              f"{est['nps']['f_med']:.3f} | Mayo true noise {mz['f_med']:.3f} | simulated " +
              ", ".join(f"{k} {v:.3f}" for k, v in diag.items()) + f"  (ratio true/estimate {rm:.3f})")
    fcorr = round(float(np.median(ratios)), 4) if ratios else 1.0
    print(f"  -> true / estimated noise frequency (median) = {fcorr}  (1.00 = the image estimate is exact)", flush=True)
    del sim0

    def evaluate(stage, over, seed_tag):
        """Run our simulator at 10 % on every calibration patient with base config + `over`; median comparison."""
        cfg = merge_config(base_cfg)
        cfg["filter"] = dict(cfg["filter"], name=over.get("filter", PRODUCTION_FILTER),
                             cutoff=over.get("cutoff", 1.0))
        cfg["nps"] = dict(cfg["nps"], freq_correction=fcorr)
        cfg["calibration"] = dict(cfg["calibration"], sigma_correction=1.0)
        cfg["z_noise_sigma_slices"] = 0.0
        for k in ("bowtie_strength", "tcm_strength", "electronic_noise_var", "noise_domain"):
            if k in over:
                cfg[k] = over[k]
        sim = NoiseSimulator(cfg, device=a.device)
        errs = []
        for p in pts:
            img, _ = p.ours(sim, DOSE_MAYO, stable_seed(p.pid, seed_tag))
            errs.append(compare(p.m(img), p.m_mayo))
        del sim
        torch.cuda.empty_cache()
        med = {k: float(np.nanmedian([e[k] for e in errs])) for k in errs[0]}
        se = np.array([e["sigma_err_pct"] for e in errs])
        med["sigma_err_iqr"] = float(np.nanpercentile(se, 75) - np.nanpercentile(se, 25))
        row = {"stage": stage, "filter": cfg["filter"]["name"], "bowtie": cfg["bowtie_strength"],
               "tcm": cfg["tcm_strength"], "electronic_noise_var": cfg["electronic_noise_var"],
               "noise_domain": cfg["noise_domain"], **med}
        print(f"  [{stage}] bowtie {row['bowtie']:4.2f} tcm {row['tcm']:4.2f} e-noise {row['electronic_noise_var']:8.1f} "
              f"{row['noise_domain']:6s}: sigma {med['sigma_err_pct']:+6.1f}% (IQR {med['sigma_err_iqr']:.1f}) "
              f"f_med {med['fmed_err_pct']:+6.1f}% f_mean {med['fmean_err_pct']:+6.1f}% profile {med['profile_rms_pct']:5.1f}% "
              f"anis {med['anisotropy_err_pct']:+6.1f}% bias {med['bias_diff_tissue_hu']:+5.1f}/"
              f"{med['bias_diff_lung_hu']:+5.1f} HU", flush=True)
        return row

    rows = []
    # ---- stage A: geometry of the noise (texture, centre-to-edge profile, direction), electronic noise off ----
    print("\nStage A: bowtie x angular tube-current modulation (texture, centre-to-edge profile, anisotropy)")
    for tcm in TCM_GRID:
        for bw in BOWTIE_GRID:
            r = evaluate("A", {"bowtie_strength": bw, "tcm_strength": tcm, "electronic_noise_var": 0.0}, f"A{bw}{tcm}")
            r["score"] = (abs(r["fmed_err_pct"]) / 5.0 + abs(r["fmean_err_pct"]) / 5.0 + r["profile_rms_pct"] / 10.0
                          + abs(r["anisotropy_err_pct"]) / 10.0)
            rows.append(r)
    if a.filter_grid:  # information only: fixed analytic filters instead of the texture copied from the scan
        for f, c in FIXED_FILTERS:
            r = evaluate("A-fixed-filter", {"filter": f, "cutoff": c, "bowtie_strength": 4.5}, f"F{f}{c}")
            r["score"] = float("nan")
            rows.append(r)
    best_a = min((r for r in rows if r["stage"] == "A"), key=lambda r: r["score"])
    geo = {"bowtie_strength": best_a["bowtie"], "tcm_strength": best_a["tcm"]}
    print(f"  -> bowtie {geo['bowtie_strength']}, tcm {geo['tcm_strength']} (score {best_a['score']:.2f})")

    # ---- stage B: electronic noise. The full-dose noise fixes I0 (quantum noise); the noise still missing at
    # 10 % is attributed to electronic noise, as Moen et al. 2021 do for the Mayo chest data. Its spatial signature
    # (more noise behind thick anatomy, in large patients) is checked through the spread across patients (IQR).
    print("\nStage B: electronic noise (level of the added noise, sigma_correction kept at 1)")
    base_row = dict(best_a, stage="B")
    curve = [(0.0, base_row)]
    sigma_correction = 1.0
    if base_row["sigma_err_pct"] >= 0:
        se2 = 0.0
        sigma_correction = round(1.0 / (1.0 + base_row["sigma_err_pct"] / 100.0), 4)
        note = "quantum noise alone already reaches the Mayo level: no electronic noise, global factor instead"
    else:
        for v in SE2_GRID:
            r = evaluate("B", dict(geo, electronic_noise_var=v), f"B{v}")
            rows.append(r)
            curve.append((v, r))
            if r["sigma_err_pct"] > 0:
                break
        (v0, r0), (v1, r1) = curve[-2], curve[-1]
        if r1["sigma_err_pct"] <= 0:
            se2 = v1
            note = "upper end of the grid reached: electronic noise set to the largest value tried"
        else:  # interpolate the zero crossing (log scale; linear from 0)
            e0, e1 = r0["sigma_err_pct"], r1["sigma_err_pct"]
            t = e0 / (e0 - e1)
            se2 = float(v0 + t * (v1 - v0)) if v0 <= 0 else float(math.exp(math.log(v0) + t * (math.log(v1) - math.log(v0))))
            se2 = float(f"{se2:.3g}")
            note = "zero crossing of the median noise-level error, interpolated"
    chosen_b = evaluate("B-chosen", dict(geo, electronic_noise_var=se2), "Bchosen")
    rows.append(chosen_b)
    excess = 100.0 * ((1 + chosen_b["sigma_err_pct"] / 100.0) / (1 + base_row["sigma_err_pct"] / 100.0) - 1.0)
    print(f"  -> electronic noise variance {se2:g} counts^2 ({note}); noise at 10 % is {excess:+.1f} % above "
          f"quantum-only (Moen et al. 2021 report +16.1 % +- 8.9 % on the Mayo chest scans); spread across patients "
          f"(IQR of the error) {base_row['sigma_err_iqr']:.1f} -> {chosen_b['sigma_err_iqr']:.1f} points")

    # ---- stage C: noise domain. log = Gaussian on line integrals (Yu 2012, Mayo's own tool); counts = Zeng 2015.
    print("\nStage C: noise added to the line integrals (log) or to the transmitted counts (counts)")
    final = dict(geo, electronic_noise_var=se2)

    def score_c(r):
        return (abs(r["sigma_err_pct"]) / 10.0 + abs(r["sigma_lung_err_pct"]) / 10.0
                + abs(r["bias_diff_tissue_hu"]) / 5.0 + abs(r["bias_diff_lung_hu"]) / 5.0)

    r_counts = evaluate("C", dict(final, noise_domain="counts"), "Ccounts")
    rows.append(r_counts)
    chosen_b["score"], r_counts["score"] = score_c(chosen_b), score_c(r_counts)
    domain = "counts" if r_counts["score"] < 0.9 * chosen_b["score"] else "log"
    print(f"  -> {domain} (score log {chosen_b['score']:.2f}, counts {r_counts['score']:.2f}; log is kept unless counts "
          f"is clearly better, because Mayo's tool works on the line integrals)")

    cfg = merge_config(base_cfg)
    cfg["filter"] = dict(cfg["filter"], name=PRODUCTION_FILTER)
    cfg["nps"] = dict(cfg["nps"], freq_correction=fcorr)
    cfg.update(final)
    cfg["noise_domain"] = domain
    cfg["calibration"] = dict(cfg["calibration"], sigma_correction=sigma_correction)
    zt = float(np.nanmedian([p.m_mayo["z_corr_adjacent"] for p in pts]))
    cfg["z_noise_sigma_slices"] = sigma_for_zcorr(zt)
    best = r_counts if domain == "counts" else chosen_b
    cfg["_calibration_info"] = {
        "version": SIMULATOR_VERSION, "patients": [p.pid for p in pts], "dose": DOSE_MAYO, "slices_per_patient": a.nz,
        "chosen_row": best, "stage_a_best": best_a, "electronic_noise_note": note,
        "noise_excess_over_quantum_only_pct": excess, "moen2021_reference_excess_pct": "16.1 +- 8.9 (Siemens chest)",
        "mayo_median_z_corr": zt, "freq_correction_ratios": ratios,
        "rule": "A: filter=scan (texture copied from each scan), bowtie x angular TCM minimise |f_med err|/5 + "
                "|f_mean err|/5 + profile-shape RMS/10 + |anisotropy err|/10 with electronic noise 0; "
                "B: I0 from the full-dose noise (sigma_correction 1), electronic noise variance = zero crossing of the "
                "median noise-level error at 10 % (fallback: global factor if quantum noise alone is enough); "
                "C: log vs counts domain by noise level + brightness, log kept unless counts is >10 % better; "
                "z sigma reproduces the median adjacent-slice correlation of the Mayo noise",
    }
    with open(os.path.join(out, "config_calibrated_mayo.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, "grid_calibration.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nChosen: filter {PRODUCTION_FILTER}, bowtie {cfg['bowtie_strength']}, tcm {cfg['tcm_strength']}, "
          f"electronic noise {cfg['electronic_noise_var']:g}, domain {domain}, sigma_correction {sigma_correction}, "
          f"z sigma {cfg['z_noise_sigma_slices']} (Mayo z-corr {zt:.2f})")
    print(f"Config: {os.path.join(out, 'config_calibrated_mayo.json')}")


def run_validation(a, cfg, ids):
    out = os.path.join(a.out, "validation")
    os.makedirs(out, exist_ok=True)
    sim = NoiseSimulator(cfg, device=a.device)
    print(f"Validation patients ({len(ids)}); filter {cfg['filter']['name']}, bowtie {cfg['bowtie_strength']}, "
          f"tcm {cfg.get('tcm_strength', 0)}, electronic noise {cfg.get('electronic_noise_var', 0):g}, "
          f"domain {cfg.get('noise_domain', 'log')}, sigma_correction {cfg['calibration']['sigma_correction']}, "
          f"z sigma {cfg['z_noise_sigma_slices']}")
    methods = ("ours", "image_domain", "white")
    rows = {k: [] for k in methods}
    nps = {k: [] for k in ("mayo",) + methods}
    example, f_axis = None, None
    for i, pid in enumerate(ids, 1):
        t0 = time.time()
        pts = load_patients(a, [pid])
        if not pts:
            continue
        p = pts[0]
        img, calib = p.ours(sim, DOSE_MAYO, stable_seed(pid, "validation"))
        imgs = {"ours": img,
                "image_domain": sim.add_noise_image_domain(p.full, DOSE_MAYO, p.sp[0], p.sp[1], stable_seed(pid, "img"), "nps"),
                "white": sim.add_noise_image_domain(p.full, DOSE_MAYO, p.sp[0], p.sp[1], stable_seed(pid, "white"), "white")}
        per = {"mayo": strip(p.m_mayo), "tags": p.tags, "alignment": p.align, "block_start_slice": p.z0,
               "n_slices_total": p.n_total, "filter_chosen": calib["filter"], "I0_median": float(np.median(calib["I0"]))}
        nps["mayo"].append(p.m_mayo["nps"])
        f_axis = p.m_mayo["nps_f"]
        for k in methods:
            mo = p.m(imgs[k])
            c = compare(mo, p.m_mayo)
            rows[k].append({"patient": pid, **c, "sigma_mayo": p.m_mayo["sigma_tissue"], "sigma_sim": mo["sigma_tissue"],
                            "fmed_mayo": p.m_mayo["f_med"], "fmed_sim": mo["f_med"]})
            nps[k].append(mo["nps"])
            per[k] = {"metrics": strip(mo), "compare": c}
        with open(os.path.join(out, f"metrics_{pid}.json"), "w") as fh:
            json.dump(per, fh, indent=1, default=float)
        c = rows["ours"][-1]
        print(f"  [{i}/{len(ids)}] {pid}: sigma {c['sigma_err_pct']:+.1f}% | f_med {c['fmed_err_pct']:+.1f}% | "
              f"bias {c['bias_diff_tissue_hu']:+.1f} HU | filter {calib['filter']['chosen']} | "
              f"(image-domain sigma {rows['image_domain'][-1]['sigma_err_pct']:+.1f}%, f_med "
              f"{rows['image_domain'][-1]['fmed_err_pct']:+.1f}%; white f_med {rows['white'][-1]['fmed_err_pct']:+.1f}%) "
              f"{time.time() - t0:.0f} s")
        if example is None:
            example = p
    if not rows["ours"]:
        sys.exit("no validation patient could be processed")
    summary = {"version": SIMULATOR_VERSION, "n_patients": len(rows["ours"]), "config": cfg}
    for k in methods:
        with open(os.path.join(out, f"validation_{k}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[k][0].keys()))
            w.writeheader()
            w.writerows(rows[k])
        keys = [x for x in rows[k][0] if x != "patient"]
        summary[k] = {"median": {x: float(np.nanmedian([r[x] for r in rows[k]])) for x in keys},
                      "share_sigma_within_10pct": float(np.mean([abs(r["sigma_err_pct"]) <= 10 for r in rows[k]]))}
    med = summary["ours"]["median"]
    summary["verdict_ours"] = {
        "1_noise_level_median_abs_err_le_10pct": abs(med["sigma_err_pct"]) <= 10.0,
        "2_texture_fmed_and_fmean_median_abs_err_le_5pct": abs(med["fmed_err_pct"]) <= 5.0 and abs(med["fmean_err_pct"]) <= 5.0,
        "3_brightness_median_abs_bias_le_5HU": abs(med["bias_diff_tissue_hu"]) <= 5.0 and abs(med["bias_diff_lung_hu"]) <= 5.0,
    }
    with open(os.path.join(out, "summary_validation.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"\nMedian over {len(rows['ours'])} held-out patients:")
    print(f"  {'':24s} {'ours':>8s} {'img-dom':>8s} {'white':>8s}")
    for x in ("sigma_err_pct", "sigma_lung_err_pct", "fmed_err_pct", "fmean_err_pct", "fpeak_err_pct",
              "profile_rms_pct", "anisotropy_err_pct",
              "edge_centre_err_pct", "zcorr_diff", "bias_diff_tissue_hu", "bias_diff_lung_hu"):
        print(f"  {x:24s} " + " ".join(f"{summary[k]['median'][x]:+8.2f}" for k in methods))
    print("VERDICT (our simulator):")
    for k, v in summary["verdict_ours"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    make_figures(out, rows, nps, np.array(f_axis), example, sim)


def make_figures(out, rows, nps, f, p, sim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GRAY, BLUE, ORANGE, AQUA = "#52514e", "#2a78d6", "#eb6834", "#1baf7a"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    sm = np.array([r["sigma_mayo"] for r in rows["ours"]])
    so = np.array([r["sigma_sim"] for r in rows["ours"]])
    lim = [0, float(np.nanmax(np.concatenate([sm, so]))) * 1.1]
    ax[0].fill_between(lim, [v * 0.9 for v in lim], [v * 1.1 for v in lim], color="#e4e3df", label="±10 %")
    ax[0].plot(lim, lim, color=GRAY, lw=1)
    ax[0].scatter(sm, so, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3, label="patient (held-out)")
    ax[0].set(xlim=lim, ylim=lim, xlabel="added noise, Mayo 10 % (HU)", ylabel="added noise, our simulator 10 % (HU)",
              title="Noise level in soft tissue")
    ax[0].legend(frameon=False, loc="upper left")
    # the pixel size differs between patients, so the curves have different lengths (same bin width): pad with NaN
    nbin = max(len(c) for c in nps["mayo"])
    f = (np.arange(nbin) + 0.5) * (f[1] - f[0])

    def norm(arr):
        c = np.full((len(arr), nbin), np.nan)
        for i, v in enumerate(arr):
            c[i, : len(v)] = v
        return np.nanmean(c / np.nansum(c, axis=1, keepdims=True), axis=0)

    for k, lab, col, ls in (("mayo", "Mayo 10 % (reference)", GRAY, "-"), ("ours", "our simulator", BLUE, "--"),
                            ("image_domain", "image-domain comparator", AQUA, ":"), ("white", "white noise", ORANGE, "-.")):
        ax[1].plot(f, norm(nps[k]), color=col, lw=2, ls=ls, label=lab)
    ax[1].set(xlabel="spatial frequency (1/mm)", ylabel="normalised NPS (64×64 ROIs)", title="Noise texture (mean over patients)")
    ax[1].legend(frameon=False)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "validation_mayo.png"), dpi=150)
    plt.close(fig)

    z = p.full.shape[0] // 2
    imgs = [("Original (100 %)", p.full[z])]
    for frac in (0.5, 0.25, 0.1):
        o, _ = p.ours(sim, frac, stable_seed(p.pid, "example", frac))
        imgs.append((f"our simulator {int(round(frac * 100))} %", o[z]))
    imgs.append(("Mayo 10 %", (p.full + p.D_mayo)[z]))
    fig, ax = plt.subplots(2, 5, figsize=(17, 7))
    for j, (t, im) in enumerate(imgs):
        ax[0, j].imshow(im, cmap="gray", vmin=-1350, vmax=150)
        ax[1, j].imshow(im, cmap="gray", vmin=-160, vmax=240)
        ax[0, j].set_title(t, fontsize=11)
        ax[0, j].axis("off")
        ax[1, j].axis("off")
    fig.text(0.005, 0.73, "lung window", rotation=90, va="center")
    fig.text(0.005, 0.27, "soft-tissue window", rotation=90, va="center")
    fig.suptitle(f"Patient {p.pid}: simulated doses vs Mayo 10 %", fontsize=13)
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    fig.savefig(os.path.join(out, f"example_doses_{p.pid}.png"), dpi=120)
    plt.close(fig)
    print(f"Figures: {out}/validation_mayo.png, {out}/example_doses_{p.pid}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["calibration", "validation"], required=True)
    ap.add_argument("--mayo", required=True, help="folder produced by download_mayo.py")
    ap.add_argument("--out", default="results_mayo")
    ap.add_argument("--config", help="JSON config (validation: the calibrated one)")
    ap.add_argument("--nz", type=int, default=48, help="contiguous central slices per patient")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="only the first N patients of the set (quick test)")
    ap.add_argument("--filter-grid", action="store_true", help="calibration: also score fixed filters (slower)")
    a = ap.parse_args()

    base = json.load(open(a.config)) if a.config else None
    if base:
        base.pop("_calibration_info", None)
    pats, calib_ids, valid_ids = split_patients(a.mayo)
    print(f"Simulator {SIMULATOR_VERSION}. Mayo pairs found: {len(pats)} -> calibration {len(calib_ids)}, "
          f"validation {len(valid_ids)}")
    if a.limit:
        calib_ids, valid_ids = calib_ids[: a.limit], valid_ids[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "split_patients.json"), "w") as fh:
        json.dump({"calibration": calib_ids, "validation": valid_ids, "rule": "sorted IDs; every 5th -> calibration"},
                  fh, indent=1)
    t0 = time.time()
    if a.mode == "calibration":
        run_calibration(a, base, calib_ids)
    else:
        if not a.config:
            print("WARNING: no --config given -> provisional defaults (not calibrated).")
        run_validation(a, merge_config(base), valid_ids)
    print(f"Total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
