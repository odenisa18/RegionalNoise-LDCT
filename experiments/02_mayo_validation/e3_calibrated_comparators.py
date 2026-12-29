#!/usr/bin/env python3
"""E3: the image-domain comparators (NPS-textured and white noise) CALIBRATED on the same 10 Mayo patients as our
simulator, then tested on the same 40 held-out patients. The existing validation is not changed.

Rules (all methods treated alike):
  - same 10 calibration and 40 test patients (split_patients from compare_with_mayo);
  - same estimator, same ROIs (NPS corners of the Mayo reference), same procedure (metrics());
  - each comparator gets ONE degree of freedom (amplitude gain fitted on the tissue noise); our simulator has more
    calibrated parameters (bowtie, TCM, electronic noise, domain, sigma_z, frequency correction), reported explicitly;
  - z-correlation: all methods get the same sigma_z from the calibrated configuration.
Reported on the 40 (median + bootstrap 95% CI over patients): tissue and lung noise error vs Mayo, Bland-Altman,
radial and 2-D NPS, centre-edge profile, z-correlation, HU bias, size subgroups, uncalibrated comparators (gain 1),
and "as in E2": comparators scaled per patient to the same tissue noise as our simulator.
Outputs: rezultate_mayo/e3_comparatori/e3_rezumat.json, e3_pacienti.csv.

  python e3_calibrated_comparators.py --mayo $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest \
      --config rezultate_mayo/calibrare/config_calibrat_mayo.json          # GPU, ~1 h
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np

from compare_with_mayo import DOSE_MAYO, compare, load_patients, merge_config, metrics, split_patients
from noise_simulator import NoiseSimulator, nps_rois, stable_seed

KEYS = ["sigma_err_pct", "sigma_lung_err_pct", "fmed_err_pct", "fmean_err_pct", "fpeak_err_pct", "nps2d_corr",
        "profile_rms_pct", "anisotropy_err_pct", "edge_centre_err_pct", "zcorr_diff", "bias_diff_tissue_hu",
        "bias_diff_lung_hu"]
METHODS = ["ours", "nps_calibrat", "white_calibrat", "nps_necalibrat", "white_necalibrat"]


def noises(p, sim):
    img, _ = p.ours(sim, DOSE_MAYO, stable_seed(p.pid, "validation"))
    nps = sim.add_noise_image_domain(p.full, DOSE_MAYO, p.sp[0], p.sp[1], stable_seed(p.pid, "img"), "nps")
    white = sim.add_noise_image_domain(p.full, DOSE_MAYO, p.sp[0], p.sp[1], stable_seed(p.pid, "white"), "white")
    return {"ours": img - p.full, "nps": nps - p.full, "white": white - p.full}


def m_of(p, D):
    return metrics(D, p.mk, p.sp[0], p.sp[1], corners=p.corners)


def nps2d(p, D):
    if not p.corners:
        return None
    return nps_rois(D, p.mk[3], p.sp[0], p.sp[1], roi=64, corners=p.corners)["nps2d"]


def corr2d(a, b):
    if a is None or b is None:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def eff_diameter_mm(p):
    z = p.full.shape[0] // 2
    return float(2 * math.sqrt(p.mk[2][z].sum() / math.pi) * p.sp[0])


def boot_median(v, n=2000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    b = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def bland_altman(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    m, s = float(v.mean()), float(v.std(ddof=1))
    return {"bias_pct": m, "loa95_pct": [m - 1.96 * s, m + 1.96 * s], "n": int(len(v)),
            "in_10pct": float(np.mean(np.abs(v) <= 10))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", required=True)
    ap.add_argument("--config", required=True, help="configuratia calibrata a simulatorului nostru")
    ap.add_argument("--out", default="rezultate_mayo")
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(a.out, "e3_comparatori")
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    _, calib_ids, valid_ids = split_patients(a.mayo)
    if a.limit:
        calib_ids, valid_ids = calib_ids[: a.limit], valid_ids[: a.limit]
    t0 = time.time()

    # 1. calibration: ONE gain per comparator (tissue noise), on the 10 patients
    ratios = {k: {"tesut": [], "plaman": []} for k in ("nps", "white")}
    for p in load_patients(a, calib_ids):
        D = noises(p, sim)
        for k in ("nps", "white"):
            mk = m_of(p, D[k])
            ratios[k]["tesut"].append(p.m_mayo["sigma_tissue"] / mk["sigma_tissue"])
            ratios[k]["plaman"].append(p.m_mayo["sigma_lung"] / mk["sigma_lung"])
        p.sinos = None
    gain = {k: float(np.nanmedian(ratios[k]["tesut"])) for k in ratios}
    gain_lung = {k: float(np.nanmedian(ratios[k]["plaman"])) for k in ratios}
    print(f"gains (tissue, used): {gain} | gains that would match the lung (reported only): {gain_lung}",
          flush=True)

    # 2-3. test on the 40
    rows = []
    for i, p in enumerate(load_patients(a, valid_ids), 1):
        D = noises(p, sim)
        ref2d = nps2d(p, p.D_mayo)
        variants = {"ours": D["ours"], "nps_calibrat": gain["nps"] * D["nps"], "white_calibrat": gain["white"] * D["white"],
                    "nps_necalibrat": D["nps"], "white_necalibrat": D["white"]}
        r = {"patient": p.pid, "diametru_efectiv_mm": eff_diameter_mm(p)}
        mets = {}
        for name, Dv in variants.items():
            mets[name] = m_of(p, Dv)
            c = compare(mets[name], p.m_mayo)
            c["nps2d_corr"] = corr2d(nps2d(p, Dv), ref2d)
            r[name] = c
        mo = mets["ours"]
        for k in ("nps", "white"):
            s = mo["sigma_tissue"] / m_of(p, D[k])["sigma_tissue"]
            mm = m_of(p, s * D[k])
            r[f"{k}_ca_E2"] = {"plaman_fata_de_al_nostru_pct": 100 * (mm["sigma_lung"] / mo["sigma_lung"] - 1),
                               "plaman_fata_de_mayo_pct": 100 * (mm["sigma_lung"] / p.m_mayo["sigma_lung"] - 1),
                               "fmean_fata_de_al_nostru_pct": 100 * (mm["f_mean"] / mo["f_mean"] - 1),
                               "fmean_fata_de_mayo_pct": 100 * (mm["f_mean"] / p.m_mayo["f_mean"] - 1),
                               "margine_centru_fata_de_al_nostru_pct": 100 * (mm["edge_to_centre"] / mo["edge_to_centre"] - 1),
                               "zcorr_minus_al_nostru": mm["z_corr_adjacent"] - mo["z_corr_adjacent"]}
        r["ours_ca_E2"] = {"plaman_fata_de_mayo_pct": r["ours"]["sigma_lung_err_pct"],
                           "fmean_fata_de_mayo_pct": r["ours"]["fmean_err_pct"]}
        rows.append(r)
        p.sinos = None
        print(f"  [{i}/{len(valid_ids)}] {p.pid} (d_ef {r['diametru_efectiv_mm']:.0f} mm): ours tissue "
              f"{r['ours']['sigma_err_pct']:+.1f}% lung {r['ours']['sigma_lung_err_pct']:+.1f}% NPS2D "
              f"{r['ours']['nps2d_corr']:.3f} | NPS cal. tissue {r['nps_calibrat']['sigma_err_pct']:+.1f}% lung "
              f"{r['nps_calibrat']['sigma_lung_err_pct']:+.1f}% NPS2D {r['nps_calibrat']['nps2d_corr']:.3f} | white cal. "
              f"lung {r['white_calibrat']['sigma_lung_err_pct']:+.1f}%", flush=True)

    dmed = float(np.median([r["diametru_efectiv_mm"] for r in rows]))
    S = {"castig_tesut_folosit": gain, "castig_plaman_doar_raportat": gain_lung, "n_test": len(rows),
         "grade_de_libertate": {"ours": "bowtie, TCM, zgomot electronic, domeniu log/counts, sigma_z, corectia de "
                                         "frecventa NPS (calibrate pe aceiasi 10 pacienti)",
                                "comparatori": "1 castig de amplitudine fiecare; textura NPS masurata din scanare (nps), "
                                               "sigma_z ca la noi"},
         "metode": {}, "bland_altman": {}, "subgrupuri_marime": {"prag_diametru_efectiv_mm": dmed}}
    for meth in METHODS:
        S["metode"][meth] = {k: {"mediana": float(np.nanmedian([r[meth][k] for r in rows])),
                                 "IC95": boot_median([r[meth][k] for r in rows])} for k in KEYS}
        S["bland_altman"][meth] = {"tesut": bland_altman([r[meth]["sigma_err_pct"] for r in rows]),
                                   "plaman": bland_altman([r[meth]["sigma_lung_err_pct"] for r in rows])}
        for gname, sel in (("mici", lambda r: r["diametru_efectiv_mm"] <= dmed),
                           ("mari", lambda r: r["diametru_efectiv_mm"] > dmed)):
            rs = [r for r in rows if sel(r)]
            S["subgrupuri_marime"].setdefault(gname, {"n": len(rs)})[meth] = {
                k: float(np.nanmedian([r[meth][k] for r in rs])) for k in ("sigma_err_pct", "sigma_lung_err_pct",
                                                                           "fmean_err_pct", "nps2d_corr")}
    for k in ("nps", "white", "ours"):
        keys = rows[0][f"{k}_ca_E2"].keys()
        S[f"{k}_ca_E2"] = {x: {"mediana": float(np.nanmedian([r[f"{k}_ca_E2"][x] for r in rows])),
                               "IC95": boot_median([r[f"{k}_ca_E2"][x] for r in rows])} for x in keys}
    json.dump(S, open(os.path.join(out, "e3_rezumat.json"), "w"), indent=1)
    with open(os.path.join(out, "e3_pacienti.csv"), "w", newline="") as fh:
        flat = [{"patient": r["patient"], "diametru_efectiv_mm": r["diametru_efectiv_mm"],
                 **{f"{m}.{k}": v for m in r if isinstance(r[m], dict) for k, v in r[m].items()}} for r in rows]
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)

    print(f"\nMedian over {len(rows)} test patients (error vs Mayo; nps2d_corr = correlation):")
    print(f"  {'':22s} " + " ".join(f"{m:>16s}" for m in METHODS))
    for k in KEYS:
        print(f"  {k:22s} " + " ".join(f"{S['metode'][m][k]['mediana']:+16.3f}" for m in METHODS))
    print("\nBland-Altman (bias; 95 % limits of agreement; fraction within +-10 %):")
    for m in METHODS:
        for reg in ("tesut", "plaman"):
            b = S["bland_altman"][m][reg]
            print(f"  {m:16s} {reg:6s} {b['bias_pct']:+6.1f}%  [{b['loa95_pct'][0]:+6.1f}; {b['loa95_pct'][1]:+6.1f}]  "
                  f"{100 * b['in_10pct']:.0f}%")
    print(f"\nSize subgroups (threshold {dmed:.0f} mm), median lung error:")
    for g in ("mici", "mari"):
        x = S["subgrupuri_marime"][g]
        print(f"  {g} (n={x['n']}): " + ", ".join(f"{m} {x[m]['sigma_lung_err_pct']:+.1f}%" for m in METHODS[:3]))
    for k in ("nps", "white"):
        e = S[f"{k}_ca_E2"]
        print(f"\nAs in E2 ({k}, same tissue noise as ours): lung vs ours "
              f"{e['plaman_fata_de_al_nostru_pct']['mediana']:+.1f}% {e['plaman_fata_de_al_nostru_pct']['IC95']}, "
              f"vs Mayo {e['plaman_fata_de_mayo_pct']['mediana']:+.1f}% (ours: "
              f"{S['ours_ca_E2']['plaman_fata_de_mayo_pct']['mediana']:+.1f}%), f_mean vs Mayo "
              f"{e['fmean_fata_de_mayo_pct']['mediana']:+.1f}% (ours {S['ours_ca_E2']['fmean_fata_de_mayo_pct']['mediana']:+.1f}%)")
    print(f"\nGATA in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
