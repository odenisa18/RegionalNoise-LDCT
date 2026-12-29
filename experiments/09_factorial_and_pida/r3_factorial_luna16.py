#!/usr/bin/env python3
"""R3: the M1-M4 factorial design on all 888 scans, 10 %, 2 realizations.

Fixed 20 Dec 2026, BEFORE running. M3 (white + the same local map) on 888, two realizations for M1-M4, the same base
random field for all four, factorial contrasts from the predictions.
Conditions (one realization = 4 conditions; both = 8):
   F<r>_M1_alb_stat   F<r>_M2_nps_stat   F<r>_M3_alb_harta   F<r>_M4_nps_harta        r = a or b
All at the same soft-tissue noise as E2 (f' from A5a). Noise models: noise_models/image_domain_models.py.
Per scan: ONE projection (for the map), one common field, 4 volumes; then fold by fold: MONAI resampling + the fold's
model, as in step 4. Volumes are deleted, predictions kept (rezultate/pas4/<conditie>/detectie).
Log checks per scan:
  * "tissue/A5a" per model = measured total noise / sigma_d0.1 from A5a; must be ~1.00 for ALL four (same tissue
    target). If the median falls outside 0.97-1.03, stop and inspect the log.
  * lung/tissue per model (descriptive; M1, M2 ~1.0-1.3; M3, M4 lower, as E2V).
Realization a only (--audit-plafon, on by default for a): audit of the -1024 HU floor on M1-M4 and on M5 (regenerated
EXACTLY as doza_10, seed "pas3", checked against A5a): mean / SD / skewness of the added noise before and after the
floor and the clipped fraction, in lung and tissue -> rezultate/art1/r3_factorial/audit_plafon_<r>.json.

  python r3_factorial_luna16.py --realizare a     # GPU, ~14-18 h (4 conditions)
  python r3_factorial_luna16.py --realizare b     # ~12-16 h (no audit)
  python r3_factorial_luna16.py --realizare a --folduri 0 --max-scanari 2 --fara-detectie   # trial, ~5 min
Resumable: folds with result_fold<k>.csv for all 4 conditions are skipped.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from revision_common import (F10, OUT1, ORIG, P2, P6, PAS4, a5a, all_scans, assemble, e2_fraction, resample_detect_fold,
                        stable, write_like)
from image_domain_models import DESCRIERE, MODELE, genereaza_m1_m4, kernel_bone, region_stats

NUME = {"M1": "M1_alb_stat", "M2": "M2_nps_stat", "M3": "M3_alb_harta", "M4": "M4_nps_harta"}


def cond_name(r, m):
    return f"F{r}_{NUME[m]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realizare", required=True, choices=["a", "b"])
    ap.add_argument("--folduri", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--audit-plafon", choices=["da", "nu", "auto"], default="auto",
                    help="auto = realization a only")
    ap.add_argument("--max-scanari", type=int, default=0, help="trial only")
    ap.add_argument("--fara-detectie", action="store_true", help="trial only: generate and check")
    a = ap.parse_args()
    audit = a.audit_plafon == "da" or (a.audit_plafon == "auto" and a.realizare == "a")

    import SimpleITK as sitk
    import torch
    from noise_simulator import NoiseSimulator, merge_config
    sys.path.insert(0, P2)
    sys.path.insert(0, P6)
    from compare_with_mayo import masks
    from noise_measurement import measure_noise_hu
    from run_e5_e2l import region_sigma
    from revision_common import CONFIG_ZGOMOT

    cfg = json.load(open(CONFIG_ZGOMOT))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    mz, meta = a5a()
    allscans = all_scans()
    conds = {m: cond_name(a.realizare, m) for m in MODELE}
    out_dir = os.path.join(OUT1, "r3_factorial")
    os.makedirs(out_dir, exist_ok=True)
    audit_p = os.path.join(out_dir, f"audit_plafon_{a.realizare}.json")
    aud = json.load(open(audit_p)) if os.path.exists(audit_p) else {}
    t_all = time.time()
    print(f"Realization {a.realizare}: " + ", ".join(f"{m} = {conds[m]} ({DESCRIERE[m]})" for m in MODELE)
          + f" | floor audit: {'yes' if audit else 'no'}", flush=True)
    for k in a.folduri:
        part = [s for s in allscans if s["fold"] == k]
        if a.max_scanari:
            part = part[: a.max_scanari]
        if all(os.path.exists(os.path.join(PAS4, c, "detectie", f"result_fold{k}.csv")) for c in conds.values()):
            print(f"== fold {k}: done", flush=True)
            continue
        t0 = time.time()
        print(f"\n== fold {k}: {len(part)} scans", flush=True)
        infos = {}
        for c in conds.values():
            os.makedirs(os.path.join(PAS4, c, "nativ"), exist_ok=True)
            ip = os.path.join(PAS4, c, "generare_info.json")
            infos[c] = json.load(open(ip)) if os.path.exists(ip) else {}
        for i, s in enumerate(part, 1):
            uid = s["uid"]
            done = [os.path.exists(os.path.join(PAS4, c, "resampled", uid, uid + ".nii.gz"))
                    or os.path.exists(os.path.join(PAS4, c, "nativ", uid + ".mhd"))
                    or os.path.exists(os.path.join(PAS4, c, "detectie", f"result_fold{k}.csv")) for c in conds.values()]
            if all(done):
                continue
            t1 = time.time()
            ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
            vol = sitk.GetArrayFromImage(ref).astype(np.float32)
            sx, sy, _ = ref.GetSpacing()
            s10 = mz.get(uid, {}).get("sigma_d0.1", np.nan)
            fp = e2_fraction(uid, mz)
            seed = stable(uid, "FACT", a.realizare)
            sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
            noises, ginfo = genereaza_m1_m4(sim, vol, fp, sinos, calib["I0"], sx, sy, seed)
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
                rec["M5"] = {"verificare_tesut_vs_a5a": chk5, "plaman": region_stats(n5, vol, sim, lung),
                             "tesut": region_stats(n5, vol, sim, tissue)}
                del n5
            del sinos
            line = []
            for m, d in zip(MODELE, done):
                c = conds[m]
                img = sim._finish(vol, noises[m])
                chk = measure_noise_hu(img, sim) / s10 if np.isfinite(s10) else np.nan
                sl, st = region_sigma(noises[m], lung), region_sigma(noises[m], tissue)
                infos[c][uid] = dict(ginfo, f_E2=fp, seed=int(seed), realizare=a.realizare, model=m,
                                     verificare_tesut_vs_a5a=chk, sigma_plaman=sl, sigma_tesut=st)
                if audit:
                    rec[m] = {"verificare_tesut_vs_a5a": chk, "plaman": region_stats(noises[m], vol, sim, lung),
                              "tesut": region_stats(noises[m], vol, sim, tissue)}
                if not d:  # conditions already done for this scan are not rewritten (the noise is identical anyway)
                    write_like(img, ref, os.path.join(PAS4, c, "nativ", uid + ".mhd"), sitk)
                line.append(f"{m} {chk:.3f} p/t {sl / st if st > 0 else float('nan'):.2f}")
                del img
            if audit:
                rec["kernel_BONE"] = kernel_bone(meta, uid)
                rec["sigma_d0.1_A5a"] = s10
                aud[uid] = rec
            del vol, noises
            torch.cuda.empty_cache()
            for c in conds.values():   # saved after each scan: nothing is lost on resume
                json.dump(infos[c], open(os.path.join(PAS4, c, "generare_info.json"), "w"), indent=1)
            if audit:
                json.dump(aud, open(audit_p, "w"), indent=1)
            extra = f" | M5 {rec['M5']['verificare_tesut_vs_a5a']:.4f}" if audit else ""
            print(f"  [{i}/{len(part)}] {uid[-12:]} tissue/A5a: " + " | ".join(line) + extra
                  + f" | {time.time() - t1:.0f} s", flush=True)
        for c in conds.values():
            json.dump(infos[c], open(os.path.join(PAS4, c, "generare_info.json"), "w"), indent=1)
        if audit:
            json.dump(aud, open(audit_p, "w"), indent=1)
        if a.fara_detectie:
            print("(--fara-detectie: the volumes stay in nativ/; delete them by hand after the trial)")
            continue
        for c in conds.values():
            if not os.path.exists(os.path.join(PAS4, c, "detectie", f"result_fold{k}.csv")):
                resample_detect_fold(c, part, k)
        print(f"== fold {k} terminat in {(time.time() - t0) / 60:.0f} min", flush=True)

    if a.fara_detectie or set(a.folduri) != set(range(10)) or a.max_scanari:
        return
    for m, c in conds.items():
        if not assemble(c, allscans):
            continue
        inf = json.load(open(os.path.join(PAS4, c, "generare_info.json")))
        v = np.array([x["verificare_tesut_vs_a5a"] for x in inf.values()], float)
        r = np.array([x["sigma_plaman"] / x["sigma_tesut"] for x in inf.values()
                      if x["sigma_tesut"] and np.isfinite(x["sigma_tesut"])], float)
        json.dump({"realizare": a.realizare, "model": m, "descriere": DESCRIERE[m], "n": len(inf),
                   "tesut_vs_a5a_mediana": float(np.nanmedian(v)), "plaman_pe_tesut_mediana": float(np.nanmedian(r))},
                  open(os.path.join(PAS4, c, "experiment_info.json"), "w"), indent=1)
        print(f"{c}: {len(inf)} scans | tissue/A5a median {np.nanmedian(v):.4f} (p5-p95 {np.nanpercentile(v, 5):.3f}-"
              f"{np.nanpercentile(v, 95):.3f}) | lung/tissue median {np.nanmedian(r):.3f}", flush=True)
    if aud:
        rez = {}
        for grup, sel in (("toate", lambda r: True), ("BONE", lambda r: r["kernel_BONE"]),
                          ("altele", lambda r: not r["kernel_BONE"])):
            rows = [r for r in aud.values() if sel(r)]
            rez[grup] = {"n": len(rows)}
            for m in ("M5",) + MODELE:
                for reg in ("plaman", "tesut"):
                    vals = [r[m][reg] for r in rows if r.get(m) and r[m].get(reg)]
                    if not vals:
                        continue
                    rez[grup][f"{m}_{reg}"] = {q: float(np.nanmedian([x[q] for x in vals])) for q in vals[0]
                                               if q != "n_voxeli"}
        json.dump(rez, open(os.path.join(out_dir, f"audit_plafon_{a.realizare}_rezumat.json"), "w"), indent=1)
        print("\nFloor audit (medians over scans): clipped fraction / mean before -> after (HU), lung:")
        for grup in rez:
            for m in ("M5",) + MODELE:
                x = rez[grup].get(f"{m}_plaman")
                if x:
                    print(f"  {grup:6s} {m}: {100 * x['fractie_plafonata']:.2f} % | {x['medie_inainte']:+.1f} -> "
                          f"{x['medie_dupa']:+.1f} | SD {x['sd_inainte']:.1f} -> {x['sd_dupa']:.1f} | skew "
                          f"{x['asim_inainte']:+.2f} -> {x['asim_dupa']:+.2f}")
    print(f"\nR3 realization {a.realizare} DONE in {(time.time() - t_all) / 3600:.1f} h")


if __name__ == "__main__":
    main()
