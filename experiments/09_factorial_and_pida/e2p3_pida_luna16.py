#!/usr/bin/env python3
"""E2P.3: the detector on PIDA noise (DICaugment NPSNoise, faithful copy) on all 888 scans, 10 %.

Fixed 20 Dec 2026, BEFORE running. Two conditions, same PIDA field per scan (seed stable(uid, "PIDA")):
  PIDA_global_d10   magnitude chosen so that the TISSUE noise (same robust estimator as E2) equals the 10 % one (A5a):
                    m = median_z(sigma_measured * sigma_correction) * sqrt(1/f' - 1) / SD_tissue(field)
  PIDA_lung_d10   magnitude chosen so that the LUNG noise equals our simulator's at 10 % (as E2L; sigma_lung_ours
                    from the E2V generation_info, same mask and region_sigma function)
PIDA (see pida_dicaugment.py and E2P.1): one 2-D field with the kernel texture, REPEATED on all slices (z-correlation
1), stationary, x magnitude, truncated to int16, added; no -1024 HU floor (as DICaugment; the detector clips its input
to [-1024, 300] HU). Unsupported kernels (Philips, Toshiba) -> "standard" (flagged in generation_info).

Interpretation rule (fixed now): size = CPM delta (PIDA - dose_10) in <= 150 HU and on all scans, patient bootstrap
95% CI (r1/r2 or a7). PIDA_global is the analogue of M2 (E2); PIDA_lung of E2L. Reported descriptively, as an
illustration of an augmentation method used in the literature (not as a validated model).
Log checks: tissue/A5a (~1.00 for PIDA_global), lung PIDA / M5 (~1.00 for PIDA_lung).

  python e2p3_pida_luna16.py                                           # GPU, ~5-7 h (no projection; 2 x detection)
  python e2p3_pida_luna16.py --folds 0 --max-scans 2 --no-detection     # trial, ~2 min
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

from revision_common import (OUT1, ORIG, P2, P6, STEP4, a5a, all_scans, assemble, e2_fraction, resample_detect_fold,
                        stable, write_like)
from image_domain_models import kernel_bone  # noqa: F401  (adds SIM_DIR and P9 to sys.path)
import pida_dicaugment as P

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = {"global": "PIDA_global_d10", "lung": "PIDA_lung_d10"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--kernels", default=os.path.join(HERE, "..", "..", "noise_models", "dicaugment_kernels"))
    ap.add_argument("--max-scans", type=int, default=0)
    ap.add_argument("--no-detection", action="store_true")
    a = ap.parse_args()
    import SimpleITK as sitk
    import torch
    from noise_simulator import NoiseSimulator, highpass, merge_config, robust_sigma, smooth_tissue_mask
    sys.path.insert(0, P2)
    sys.path.insert(0, P6)
    from compare_with_mayo import masks
    from noise_measurement import measure_noise_hu
    from run_e5_e2l import region_sigma
    from revision_common import CONFIG_NOISE
    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device="cpu")   # estimator only; no projection
    cal = sim.cfg["calibration"]
    mz, meta = a5a()
    e2v_p = os.path.join(STEP4, "E2V_nps_d10", "generation_info.json")
    e2v = json.load(open(e2v_p)) if os.path.exists(e2v_p) else {}
    if not e2v:
        print("WARNING: E2V generation_info missing -> PIDA_lung has no target; run only after E2V")
    allscans = all_scans()
    t_all = time.time()
    for k in a.folds:
        part = [s for s in allscans if s["fold"] == k]
        if a.max_scans:
            part = part[: a.max_scans]
        if all(os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")) for c in CONDS.values()):
            print(f"== fold {k}: done", flush=True)
            continue
        t0 = time.time()
        print(f"\n== fold {k}: {len(part)} scans", flush=True)
        infos = {}
        for c in CONDS.values():
            os.makedirs(os.path.join(STEP4, c, "native"), exist_ok=True)
            ip = os.path.join(STEP4, c, "generation_info.json")
            infos[c] = json.load(open(ip)) if os.path.exists(ip) else {}
        for i, s in enumerate(part, 1):
            uid = s["uid"]
            done = {v: (os.path.exists(os.path.join(STEP4, c, "resampled", uid, uid + ".nii.gz"))
                        or os.path.exists(os.path.join(STEP4, c, "native", uid + ".mhd"))
                        or os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")))
                    for v, c in CONDS.items()}
            if all(done.values()):
                continue
            t1 = time.time()
            ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
            vol = sitk.GetArrayFromImage(ref).astype(np.float32)
            sx, sy, _ = ref.GetSpacing()
            Z, H, W = vol.shape
            kname, exact = P.map_kernel((meta.get(uid) or {}).get("kernel"))
            field = P.unit_field_2d(a.kernels, kname, (H, W), sx, sy, stable(uid, "PIDA"))
            # SD of the field (x1) measured with the SAME estimator as E2, in each slice's tissue
            ft = torch.from_numpy(field.astype(np.float32))
            e_u, s_m = [], []
            for z0 in range(0, Z, 32):
                hu = torch.from_numpy(np.ascontiguousarray(vol[z0: z0 + 32]))
                mk = smooth_tissue_mask(hu, cal)
                s_m.append(robust_sigma(highpass(hu, cal["blur_sigma_px"]), mk, cal["min_pixels"]))
                e_u.append(robust_sigma(highpass(ft[None].expand(hu.shape[0], H, W).contiguous(), cal["blur_sigma_px"]),
                                        mk, cal["min_pixels"]))
            e_u, s_m = np.concatenate(e_u), np.concatenate(s_m)
            fp = e2_fraction(uid, mz)
            m_g = float(np.nanmedian(s_m * float(cal.get("sigma_correction", 1.0))) * math.sqrt(1.0 / fp - 1.0)
                        / np.nanmedian(e_u))
            tissue, lung, _, _ = masks(vol)
            unit3 = np.broadcast_to(field.astype(np.float32)[None], vol.shape)
            sl_unit = region_sigma(unit3, lung)
            sl_sim = (e2v.get(uid) or {}).get("sigma_lung_ours", float("nan"))
            m_l = float(sl_sim / sl_unit) if np.isfinite(sl_sim) and sl_unit > 0 else float("nan")
            s10 = mz.get(uid, {}).get("sigma_d0.1", np.nan)
            line = []
            for v, mag in (("global", m_g), ("lung", m_l)):
                c = CONDS[v]
                fallback = not np.isfinite(mag)
                if fallback:
                    mag = m_g
                img = P.add_pida_zhw(vol, field, mag)
                chk = measure_noise_hu(img, sim) / s10 if np.isfinite(s10) else np.nan
                rl = region_sigma(img - vol, lung) / sl_sim if np.isfinite(sl_sim) and sl_sim > 0 else float("nan")
                infos[c][uid] = {"kernel_dicom": (meta.get(uid) or {}).get("kernel"), "kernel_pida": kname,
                                 "kernel_exact": exact, "magnitude_hu": mag, "f_E2": fp, "without_target_lung": fallback,
                                 "check_tissue_vs_a5a": chk, "lung_pida_per_ours": rl}
                if not done[v]:
                    write_like(img, ref, os.path.join(STEP4, c, "native", uid + ".mhd"), sitk)
                line.append(f"{v} m {mag:5.1f} tissue/A5a {chk:.3f} lung/M5 {rl:.3f}")
                del img
            print(f"  [{i}/{len(part)}] {uid[-12:]} {kname}{'' if exact else '*'} | " + " | ".join(line)
                  + f" | {time.time() - t1:.0f} s", flush=True)
            del vol
            for c in CONDS.values():   # saved after each scan (safe resume)
                json.dump(infos[c], open(os.path.join(STEP4, c, "generation_info.json"), "w"), indent=1)
        for c in CONDS.values():
            json.dump(infos[c], open(os.path.join(STEP4, c, "generation_info.json"), "w"), indent=1)
        if a.no_detection:
            print("(--no-detection: the volumes stay in native/; delete them by hand after the trial)")
            continue
        for c in CONDS.values():
            if not os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")):
                resample_detect_fold(c, part, k)
        print(f"== fold {k} finished in {(time.time() - t0) / 60:.0f} min", flush=True)
    if a.no_detection or a.max_scans or set(a.folds) != set(range(10)):
        return
    for c in CONDS.values():
        if assemble(c, allscans):
            inf = json.load(open(os.path.join(STEP4, c, "generation_info.json")))
            v = np.array([x["check_tissue_vs_a5a"] for x in inf.values()], float)
            r = np.array([x["lung_pida_per_ours"] for x in inf.values()], float)
            n_inexact = sum(1 for x in inf.values() if not x["kernel_exact"])
            print(f"{c}: tissue/A5a median {np.nanmedian(v):.3f} | lung PIDA/M5 median {np.nanmedian(r):.3f} | "
                  f"kernel replaced by 'standard' on {n_inexact} scans", flush=True)
    os.makedirs(os.path.join(OUT1, "e2p"), exist_ok=True)
    print(f"\nE2P.3 DONE in {(time.time() - t_all) / 3600:.1f} h; comparisons: r1_cpm_audit.py, r2_hu_threshold.py, "
          f"a7 (PIDA pairs)")


if __name__ == "__main__":
    main()
