#!/usr/bin/env python3
"""E2P.2: PIDA (DICaugment) vs the Mayo reference, on the same 40 test patients. GPU, ~40 min.

Fixed 20 Dec 2026, BEFORE running. Three PIDA variants per patient (same field, seed stable_seed(pid, "PIDA")):
  PIDA_original  magnitude as the DICaugment default: uniform (50, 150) HU (seed per patient);
  PIDA_global    magnitude matched to the TISSUE noise (E3 estimator), plus ONE gain calibrated on the 10
                 calibration patients (exactly the E3 / R5 procedure);
  PIDA_plaman    magnitude matched to our simulator's LUNG noise for that patient (as E2L).
Kernel: DICOM tag of the Mayo patient -> DICaugment name (pida_dicaugment.map_kernel).
Metrics vs Mayo (same functions as E3): tissue and lung noise error, RNR = sigma_lung / sigma_tissue and its error,
RNME = root mean square of the lung and tissue errors (%), f_mean, 2-D NPS correlation, z-correlation (PIDA: 1 by
construction), plus M5 on the same patients as reference.
Outputs: rezultate_mayo/e2p2_pida/{e2p2_rezumat.json, e2p2_pacienti.csv}.

  python e2p2_mayo_pida.py --mayo $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

from revision_common import CONFIG_ZGOMOT, P2
import pida_dicaugment as P

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, P2)
from compare_with_mayo import DOSE_MAYO, compare, load_patients, merge_config, metrics, split_patients  # noqa: E402
from e3_calibrated_comparators import bland_altman, boot_median, corr2d, nps2d  # noqa: E402
from noise_simulator import NoiseSimulator, stable_seed  # noqa: E402

VAR = ("M5", "PIDA_original", "PIDA_global", "PIDA_plaman")
KEYS = ["sigma_err_pct", "sigma_lung_err_pct", "rnr", "rnr_err_pct", "rnme_pct", "fmean_err_pct", "nps2d_corr",
        "zcorr_diff", "edge_centre_err_pct"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", required=True)
    ap.add_argument("--config", default=CONFIG_ZGOMOT)
    ap.add_argument("--kerneluri", default=os.path.join(HERE, "..", "..", "noise_models", "dicaugment_kernels"))
    ap.add_argument("--out", default=os.path.join(P2, "rezultate_mayo"))
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(a.out, "e2p2_pida")
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    _, calib_ids, valid_ids = split_patients(a.mayo)
    if a.limit:
        calib_ids, valid_ids = calib_ids[: a.limit], valid_ids[: a.limit]
    t0 = time.time()
    mo = lambda p, D: metrics(D, p.mk, p.sp[0], p.sp[1], corners=p.corners)  # noqa: E731

    def variants(p):
        img, _ = p.ours(sim, DOSE_MAYO, stable_seed(p.pid, "validation"))
        D5 = img - p.full
        m5 = mo(p, D5)
        kname, exact = P.map_kernel(p.tags.get("kernel"))
        Z, H, W = p.full.shape
        field = P.unit_field_2d(a.kerneluri, kname, (H, W), p.sp[0], p.sp[1], stable_seed(p.pid, "PIDA"))
        unit = P.add_pida_zhw(np.zeros_like(p.full), field, 1000.0) / 1000.0   # field x1 (without the int16 loss)
        mu = mo(p, unit)
        target_t = m5["sigma_tissue"]   # "as E2" target: same tissue noise as our simulator
        rs = np.random.RandomState(stable_seed(p.pid, "PIDA_mag") & 0xFFFFFFFF)
        mags = {"PIDA_original": float(rs.uniform(50, 150)),
                "PIDA_global": target_t / mu["sigma_tissue"],
                "PIDA_plaman": m5["sigma_lung"] / mu["sigma_lung"]}
        D = {"M5": D5}
        for v, m in mags.items():
            D[v] = P.add_pida_zhw(p.full, field, m) - p.full
        p.sinos = None
        return D, mags, kname, exact

    gains = []
    for p in load_patients(a, calib_ids):
        D, _, _, _ = variants(p)
        gains.append(p.m_mayo["sigma_tissue"] / mo(p, D["PIDA_global"])["sigma_tissue"])
    g = float(np.nanmedian(gains))
    print(f"PIDA_global gain (tissue, on the {len(gains)} calibration patients): {g:.3f}", flush=True)
    rows = []
    for i, p in enumerate(load_patients(a, valid_ids), 1):
        D, mags, kname, exact = variants(p)
        D["PIDA_global"] = g * D["PIDA_global"]
        ref2d = nps2d(p, p.D_mayo)
        rm = p.m_mayo["sigma_lung"] / p.m_mayo["sigma_tissue"]
        r = {"patient": p.pid, "kernel_dicom": p.tags.get("kernel"), "kernel_pida": kname, "kernel_exact": exact,
             "rnr_mayo": rm, "magnitudini": mags}
        for v in VAR:
            mm = mo(p, D[v])
            c = compare(mm, p.m_mayo)
            c["nps2d_corr"] = corr2d(nps2d(p, D[v]), ref2d)
            c["rnr"] = mm["sigma_lung"] / mm["sigma_tissue"] if mm["sigma_tissue"] > 0 else float("nan")
            c["rnr_err_pct"] = 100.0 * (c["rnr"] / rm - 1.0)
            c["rnme_pct"] = math.sqrt(0.5 * (c["sigma_err_pct"] ** 2 + c["sigma_lung_err_pct"] ** 2))
            r[v] = c
        rows.append(r)
        print(f"  [{i}/{len(valid_ids)}] {p.pid} {kname}{'' if exact else '*'}: RNR Mayo {rm:.3f} | " +
              " | ".join(f"{v} RNR {r[v]['rnr']:.3f} z {r[v]['zcorr_diff']:+.2f}" for v in VAR), flush=True)
    S = {"castig_PIDA_global": g, "n_test": len(rows), "metode": {}, "bland_altman": {},
         "rnr_mayo_mediana": float(np.nanmedian([r["rnr_mayo"] for r in rows])),
         "kerneluri": sorted({f"{r['kernel_dicom']} -> {r['kernel_pida']}" for r in rows})}
    for v in VAR:
        S["metode"][v] = {k: {"mediana": float(np.nanmedian([r[v][k] for r in rows])),
                              "IC95": boot_median([r[v][k] for r in rows])} for k in KEYS}
        S["bland_altman"][v] = {"tesut": bland_altman([r[v]["sigma_err_pct"] for r in rows]),
                                "plaman": bland_altman([r[v]["sigma_lung_err_pct"] for r in rows])}
    json.dump(S, open(os.path.join(out, "e2p2_rezumat.json"), "w"), indent=1)
    with open(os.path.join(out, "e2p2_pacienti.csv"), "w", newline="") as fh:
        flat = [{"patient": r["patient"], "kernel_pida": r["kernel_pida"], "rnr_mayo": r["rnr_mayo"],
                 **{f"{v}.{k}": r[v][k] for v in VAR for k in KEYS}} for r in rows]
        w = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    print(f"\nMedian over {len(rows)} patients (Mayo RNR {S['rnr_mayo_mediana']:.3f}); kernels: {S['kerneluri']}")
    print(f"  {'':20s} " + " ".join(f"{v:>14s}" for v in VAR))
    for k in KEYS:
        print(f"  {k:20s} " + " ".join(f"{S['metode'][v][k]['mediana']:+14.3f}" for v in VAR))
    print(f"\nGATA in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
