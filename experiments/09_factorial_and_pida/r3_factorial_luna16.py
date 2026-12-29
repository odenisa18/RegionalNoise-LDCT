#!/usr/bin/env python3
"""R3: the M1-M4 factorial design on all 888 scans, 10 %, 2 realizations.

Fixed 20 Dec 2026, BEFORE running. M3 (white + the same local map) on 888, two realizations for M1-M4, the same base
random field for all four, factorial contrasts from the predictions.
Conditions (one realization = 4 conditions; both = 8):
   F<r>_M1_white_global   F<r>_M2_nps_global   F<r>_M3_white_map   F<r>_M4_nps_map        r = a or b
All at the same soft-tissue noise as E2 (f' from A5a). Noise models: noise_models/image_domain_models.py.
Per scan: ONE projection (for the map), one common field, 4 volumes; then fold by fold: MONAI resampling + the fold's
model, as in step 4. Volumes are deleted, predictions kept (results/step4/<condition>/detection).
Log checks per scan:
  * "tissue/A5a" per model = measured total noise / sigma_d0.1 from A5a; must be ~1.00 for ALL four (same tissue
    target). If the median falls outside 0.97-1.03, stop and inspect the log.
  * lung/tissue per model (descriptive; M1, M2 ~1.0-1.3; M3, M4 lower, as E2V).
Realization a only (--audit-ceiling, on by default for a): audit of the -1024 HU floor on M1-M4 and on M5 (regenerated
EXACTLY as dose_10, seed "pas3", checked against A5a): mean / SD / skewness of the added noise before and after the
floor and the clipped fraction, in lung and tissue -> results/paper1/r3_factorial/audit_ceiling_<r>.json.

  python r3_factorial_luna16.py --realization a     # GPU, ~14-18 h (4 conditions)
  python r3_factorial_luna16.py --realization b     # ~12-16 h (no audit)
  python r3_factorial_luna16.py --realization a --folds 0 --max-scans 2 --no-detection   # trial, ~5 min
Resumable: folds with result_fold<k>.csv for all 4 conditions are skipped.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from revision_common import (F10, OUT1, ORIG, P2, P6, STEP4, a5a, all_scans, assemble, e2_fraction, resample_detect_fold,
                        stable, write_like)
from image_domain_models import DESCRIPTION, MODELS, generate_m1_m4, kernel_bone, region_stats

NAME = {"M1": "M1_white_global", "M2": "M2_nps_global", "M3": "M3_white_map", "M4": "M4_nps_map"}


def cond_name(r, m):
    return f"F{r}_{NAME[m]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realization", required=True, choices=["a", "b"])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--audit-ceiling", choices=["yes", "no", "auto"], default="auto",
                    help="auto = realization a only")
    ap.add_argument("--max-scans", type=int, default=0, help="trial only")
    ap.add_argument("--no-detection", action="store_true", help="trial only: generate and check")
    a = ap.parse_args()
    audit = a.audit_ceiling == "yes" or (a.audit_ceiling == "auto" and a.realization == "a")

    import SimpleITK as sitk
    import torch
    from noise_simulator import NoiseSimulator, merge_config
    sys.path.insert(0, P2)
    sys.path.insert(0, P6)
    from compare_with_mayo import masks
    from noise_measurement import measure_noise_hu
    from run_e5_e2l import region_sigma
    from revision_common import CONFIG_NOISE

    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    mz, meta = a5a()
    allscans = all_scans()
    conds = {m: cond_name(a.realization, m) for m in MODELS}
    out_dir = os.path.join(OUT1, "r3_factorial")
    os.makedirs(out_dir, exist_ok=True)
    audit_p = os.path.join(out_dir, f"audit_ceiling_{a.realization}.json")
    aud = json.load(open(audit_p)) if os.path.exists(audit_p) else {}
    t_all = time.time()
    print(f"Realization {a.realization}: " + ", ".join(f"{m} = {conds[m]} ({DESCRIPTION[m]})" for m in MODELS)
          + f" | floor audit: {'yes' if audit else 'no'}", flush=True)
    for k in a.folds:
        part = [s for s in allscans if s["fold"] == k]
        if a.max_scans:
            part = part[: a.max_scans]
        if all(os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")) for c in conds.values()):
            print(f"== fold {k}: done", flush=True)
            continue
        t0 = time.time()
        print(f"\n== fold {k}: {len(part)} scans", flush=True)
        infos = {}
        for c in conds.values():
            os.makedirs(os.path.join(STEP4, c, "native"), exist_ok=True)
            ip = os.path.join(STEP4, c, "generation_info.json")
            infos[c] = json.load(open(ip)) if os.path.exists(ip) else {}
        for i, s in enumerate(part, 1):
            uid = s["uid"]
            done = [os.path.exists(os.path.join(STEP4, c, "resampled", uid, uid + ".nii.gz"))
                    or os.path.exists(os.path.join(STEP4, c, "native", uid + ".mhd"))
                    or os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")) for c in conds.values()]
            if all(done):
                continue
            t1 = time.time()
            ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
            vol = sitk.GetArrayFromImage(ref).astype(np.float32)
            sx, sy, _ = ref.GetSpacing()
            s10 = mz.get(uid, {}).get("sigma_d0.1", np.nan)
            fp = e2_fraction(uid, mz)
            seed = stable(uid, "FACT", a.realization)
            sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
            noises, ginfo = generate_m1_m4(sim, vol, fp, sinos, calib["I0"], sx, sy, seed)
            tissue, lung, _, _ = masks(vol)
            rec = {}
            if audit:
                floor = sim.cfg.get("output_floor_hu")
                sim.cfg["output_floor_hu"] = None
                try:
                    n5 = sim.add_noise(vol, sinos, calib["I0"], F10, sx, sy, stable(uid, "pas3", F10)) - vol
                finally:
                    sim.cfg["output_floor_hu"] = floor
                chk5 = measure_noise_hu(sim._finish(vol, n5), sim) / s10 if np.isfinite(s10) else np.nan
                rec["M5"] = {"check_tissue_vs_a5a": chk5, "lung": region_stats(n5, vol, sim, lung),
                             "tissue": region_stats(n5, vol, sim, tissue)}
                del n5
            del sinos
            line = []
            for m, d in zip(MODELS, done):
                c = conds[m]
                img = sim._finish(vol, noises[m])
                chk = measure_noise_hu(img, sim) / s10 if np.isfinite(s10) else np.nan
                sl, st = region_sigma(noises[m], lung), region_sigma(noises[m], tissue)
                infos[c][uid] = dict(ginfo, f_E2=fp, seed=int(seed), realization=a.realization, model=m,
                                     check_tissue_vs_a5a=chk, sigma_lung=sl, sigma_tissue=st)
                if audit:
                    rec[m] = {"check_tissue_vs_a5a": chk, "lung": region_stats(noises[m], vol, sim, lung),
                              "tissue": region_stats(noises[m], vol, sim, tissue)}
                if not d:  # conditions already done for this scan are not rewritten (the noise is identical anyway)
                    write_like(img, ref, os.path.join(STEP4, c, "native", uid + ".mhd"), sitk)
                line.append(f"{m} {chk:.3f} p/t {sl / st if st > 0 else float('nan'):.2f}")
                del img
            if audit:
                rec["kernel_BONE"] = kernel_bone(meta, uid)
                rec["sigma_d0.1_A5a"] = s10
                aud[uid] = rec
            del vol, noises
            torch.cuda.empty_cache()
            for c in conds.values():   # saved after each scan: nothing is lost on resume
                json.dump(infos[c], open(os.path.join(STEP4, c, "generation_info.json"), "w"), indent=1)
            if audit:
                json.dump(aud, open(audit_p, "w"), indent=1)
            extra = f" | M5 {rec['M5']['check_tissue_vs_a5a']:.4f}" if audit else ""
            print(f"  [{i}/{len(part)}] {uid[-12:]} tissue/A5a: " + " | ".join(line) + extra
                  + f" | {time.time() - t1:.0f} s", flush=True)
        for c in conds.values():
            json.dump(infos[c], open(os.path.join(STEP4, c, "generation_info.json"), "w"), indent=1)
        if audit:
            json.dump(aud, open(audit_p, "w"), indent=1)
        if a.no_detection:
            print("(--no-detection: the volumes stay in native/; delete them by hand after the trial)")
            continue
        for c in conds.values():
            if not os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")):
                resample_detect_fold(c, part, k)
        print(f"== fold {k} finished in {(time.time() - t0) / 60:.0f} min", flush=True)

    if a.no_detection or set(a.folds) != set(range(10)) or a.max_scans:
        return
    for m, c in conds.items():
        if not assemble(c, allscans):
            continue
        inf = json.load(open(os.path.join(STEP4, c, "generation_info.json")))
        v = np.array([x["check_tissue_vs_a5a"] for x in inf.values()], float)
        r = np.array([x["sigma_lung"] / x["sigma_tissue"] for x in inf.values()
                      if x["sigma_tissue"] and np.isfinite(x["sigma_tissue"])], float)
        json.dump({"realization": a.realization, "model": m, "description": DESCRIPTION[m], "n": len(inf),
                   "tissue_vs_a5a_median": float(np.nanmedian(v)), "lung_per_tissue_median": float(np.nanmedian(r))},
                  open(os.path.join(STEP4, c, "experiment_info.json"), "w"), indent=1)
        print(f"{c}: {len(inf)} scans | tissue/A5a median {np.nanmedian(v):.4f} (p5-p95 {np.nanpercentile(v, 5):.3f}-"
              f"{np.nanpercentile(v, 95):.3f}) | lung/tissue median {np.nanmedian(r):.3f}", flush=True)
    if aud:
        results = {}
        for group, sel in (("all", lambda r: True), ("BONE", lambda r: r["kernel_BONE"]),
                          ("others", lambda r: not r["kernel_BONE"])):
            rows = [r for r in aud.values() if sel(r)]
            results[group] = {"n": len(rows)}
            for m in ("M5",) + MODELS:
                for reg in ("lung", "tissue"):
                    vals = [r[m][reg] for r in rows if r.get(m) and r[m].get(reg)]
                    if not vals:
                        continue
                    results[group][f"{m}_{reg}"] = {q: float(np.nanmedian([x[q] for x in vals])) for q in vals[0]
                                               if q != "n_voxels"}
        json.dump(results, open(os.path.join(out_dir, f"audit_ceiling_{a.realization}_summary.json"), "w"), indent=1)
        print("\nFloor audit (medians over scans): clipped fraction / mean before -> after (HU), lung:")
        for group in results:
            for m in ("M5",) + MODELS:
                x = results[group].get(f"{m}_lung")
                if x:
                    print(f"  {group:6s} {m}: {100 * x['fraction_capped']:.2f} % | {x['mean_before']:+.1f} -> "
                          f"{x['mean_after']:+.1f} | SD {x['sd_before']:.1f} -> {x['sd_after']:.1f} | skew "
                          f"{x['asym_before']:+.2f} -> {x['asym_after']:+.2f}")
    print(f"\nR3 realization {a.realization} DONE in {(time.time() - t_all) / 3600:.1f} h")


if __name__ == "__main__":
    main()
