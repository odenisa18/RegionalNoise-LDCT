#!/usr/bin/env python3
"""R5: Mayo validation of M1-M4. GPU, ~1-1.5 h.

Same procedure as E3 (e3_calibrated_comparators.py), extended to the four image-domain models of the factorial design:
same 10 calibration and 40 test patients, same estimator and ROIs, ONE amplitude gain per model (fitted on the tissue
noise of the 10). M1-M4 start from the same base field per patient (image_domain_models.py); the local map uses the
sinograms and calibrated I0 of our simulator for that patient (as E2V). Reported: lung / soft-tissue noise ratio
(RNR = sigma_lung / sigma_tissue) and its error vs Mayo; lung and tissue noise errors (Bland-Altman); axial
correlation vs Mayo; NPS (f_mean, f_med, 2-D correlation); centre-edge profile. M5 is recomputed on the same
patients with the validation seed, for comparison.
Outputs: rezultate_mayo/r5_m1_m4/{r5_rezumat.json, r5_pacienti.csv}.

  python r5_mayo_image_models.py --mayo $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest [--limit 2]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from revision_common import CONFIG_ZGOMOT, P2
from image_domain_models import MODELE, genereaza_m1_m4

sys.path.insert(0, P2)
from compare_with_mayo import DOSE_MAYO, compare, load_patients, merge_config, metrics, split_patients  # noqa: E402
from e3_calibrated_comparators import bland_altman, boot_median, corr2d, nps2d  # noqa: E402
from noise_simulator import NoiseSimulator, stable_seed  # noqa: E402

KEYS = ["sigma_err_pct", "sigma_lung_err_pct", "rnr", "rnr_err_pct", "fmed_err_pct", "fmean_err_pct", "nps2d_corr",
        "profile_rms_pct", "edge_centre_err_pct", "zcorr_diff", "bias_diff_lung_hu"]


def noises(p, sim):
    img, calib = p.ours(sim, DOSE_MAYO, stable_seed(p.pid, "validation"))   # exactly as the validation and E3
    raw, info = genereaza_m1_m4(sim, p.full, DOSE_MAYO, p.sinos, calib["I0"], p.sp[0], p.sp[1],
                                stable_seed(p.pid, "factorial"))
    D = {"M5": img - p.full}
    for m in MODELE:   # output floor, as for the E3 comparators (add_noise_image_domain goes through _finish)
        D[m] = sim._finish(p.full, raw[m]) - p.full
    return D, info


def rnr(m):
    return m["sigma_lung"] / m["sigma_tissue"] if m["sigma_tissue"] > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", required=True)
    ap.add_argument("--config", default=CONFIG_ZGOMOT)
    ap.add_argument("--out", default=os.path.join(P2, "rezultate_mayo"))
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(a.out, "r5_m1_m4")
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    _, calib_ids, valid_ids = split_patients(a.mayo)
    if a.limit:
        calib_ids, valid_ids = calib_ids[: a.limit], valid_ids[: a.limit]
    t0 = time.time()
    mo = lambda p, D: metrics(D, p.mk, p.sp[0], p.sp[1], corners=p.corners)  # noqa: E731

    ratios = {m: [] for m in MODELE}
    for p in load_patients(a, calib_ids):
        D, _ = noises(p, sim)
        for m in MODELE:
            ratios[m].append(p.m_mayo["sigma_tissue"] / mo(p, D[m])["sigma_tissue"])
        p.sinos = None
    gain = {m: float(np.nanmedian(ratios[m])) for m in MODELE}
    print(f"gains (tissue, on the {len(ratios['M1'])} calibration patients): {gain}", flush=True)

    rows = []
    for i, p in enumerate(load_patients(a, valid_ids), 1):
        D, info = noises(p, sim)
        ref2d = nps2d(p, p.D_mayo)
        r = {"patient": p.pid, "rnr_mayo": rnr(p.m_mayo), "info": info}
        for name in ("M5",) + MODELE:
            Dv = D[name] if name == "M5" else gain[name] * D[name]
            mm = mo(p, Dv)
            c = compare(mm, p.m_mayo)
            c["nps2d_corr"] = corr2d(nps2d(p, Dv), ref2d)
            c["rnr"] = rnr(mm)
            c["rnr_err_pct"] = 100.0 * (c["rnr"] / r["rnr_mayo"] - 1.0)
            r[name] = c
        rows.append(r)
        p.sinos = None
        print(f"  [{i}/{len(valid_ids)}] {p.pid}: Mayo RNR {r['rnr_mayo']:.3f} | " +
              " | ".join(f"{m} {r[m]['rnr']:.3f} (lung {r[m]['sigma_lung_err_pct']:+.0f}%)" for m in ("M5",) + MODELE),
              flush=True)
    S = {"castig_tesut": gain, "n_test": len(rows), "metode": {}, "bland_altman": {},
         "rnr_mayo_mediana": float(np.nanmedian([r["rnr_mayo"] for r in rows]))}
    for m in ("M5",) + MODELE:
        S["metode"][m] = {k: {"mediana": float(np.nanmedian([r[m][k] for r in rows])),
                              "IC95": boot_median([r[m][k] for r in rows])} for k in KEYS}
        S["bland_altman"][m] = {"tesut": bland_altman([r[m]["sigma_err_pct"] for r in rows]),
                                "plaman": bland_altman([r[m]["sigma_lung_err_pct"] for r in rows])}
    json.dump(S, open(os.path.join(out, "r5_rezumat.json"), "w"), indent=1)
    with open(os.path.join(out, "r5_pacienti.csv"), "w", newline="") as fh:
        flat = [{"patient": r["patient"], "rnr_mayo": r["rnr_mayo"],
                 **{f"{m}.{k}": v for m in ("M5",) + MODELE for k, v in r[m].items()}} for r in rows]
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    print(f"\nMedian over {len(rows)} patients (Mayo RNR {S['rnr_mayo_mediana']:.3f}):")
    print(f"  {'':20s} " + " ".join(f"{m:>10s}" for m in ("M5",) + MODELE))
    for k in KEYS:
        print(f"  {k:20s} " + " ".join(f"{S['metode'][m][k]['mediana']:+10.3f}" for m in ("M5",) + MODELE))
    print(f"\nGATA in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
