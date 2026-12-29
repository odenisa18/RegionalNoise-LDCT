#!/usr/bin/env python3
"""E-C2 (common clipping convention): the detector on M2, M4 and M5 without the early -1024 HU floor. GPU.

Written 29 Dec 2026, before the run (review, section 3.5 and P1; raised to P0 only if the rule fixed in
ec1_chain_luna16.py triggers). Tests the moment of the clipping, not its removal: the detector window
(ScaleIntensityRanged, [-1024, 300] HU) still clips every model at the same, final stage, after resampling.
  C0  the existing processing: floor at -1024 HU before storage (R3a: Fa_M2_nps_global, Fa_M4_nps_map; M5 = dose_10)
  C1  no early floor: the same noise fields (realization a of R3, the dose_10 seed for M5), stored without the
      floor (voxels of the original below -1500 HU are still kept, as in C0), then the same resampling and detector
The amplitude is not refitted (one factor at a time; a version re-matched after clipping would be a separate
ablation). Conditions: EC2_M2_nps_global_without_floor, EC2_M4_nps_map_without_floor, EC2_M5_without_floor.
Scans: the <= 150 HU stratum (593 scans: sigma_d0.1 <= 150 HU from A5a) by default; --all for all 888.
Stop check, every scan: the noise before the floor reproduces the R3a audit (region_stats sd_before, lung and
tissue, relative 1e-3, audit_ceiling_a.json).
Analysis (--analysis, CPU): CPM per condition; C1 - C0 per model; M2 - M5, M4 - M5 and A_NPS = M4 - M2 under C0 and
under C1, and the change of each contrast (C1 - C0); patient bootstrap, 2000 replicates, seed 4 (as R4).
Output: results/step4/<condition>/ (predictions), results/paper1/ec2_convention/ec2_summary.json

  cd ~/project/09_factorial_and_pida
  python ec2_common_clipping.py --folds 0 --max-scans 2 --no-detection   # trial (~3 min)
  python ec2_common_clipping.py                                               # ~10-12 h (593 scans x 3)
  python ec2_common_clipping.py --analysis
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from revision_common import (CONFIG_NOISE, F10, ORIG, OUT1, P2, STEP4, a5a, all_scans, ci, cpm_of, e2_fraction,
                        load_annotations, load_per, load_scans, patient_resamples, resample_detect_fold, stable,
                        write_like)
from image_domain_models import generate_m1_m4, kernel_bone, region_stats

C1 = {"M2": "EC2_M2_nps_global_without_floor", "M4": "EC2_M4_nps_map_without_floor", "M5": "EC2_M5_without_floor"}
C0 = {"M2": "Fa_M2_nps_global", "M4": "Fa_M4_nps_map", "M5": "dose_10"}
TOL_REL = 1e-3


def stop(msg):
    """A failed check: exit code 126, so free_gpu.sh does not start the run again."""
    print(f"STOP: {msg}", flush=True)
    sys.exit(126)


def low_stratum(uid, mz):
    s = (mz.get(uid) or {}).get("sigma_d0.1", np.inf)
    return bool(np.isfinite(s) and s <= 150)


def finish_nofloor(sim, vol, noise):
    floor = sim.cfg.get("output_floor_hu")
    sim.cfg["output_floor_hu"] = None
    try:
        return sim._finish(vol, noise)
    finally:
        sim.cfg["output_floor_hu"] = floor


def assemble_subset(cond, scans):
    det = os.path.join(STEP4, cond, "detection")
    folds = sorted({int(s["fold"]) for s in scans})
    miss = [k for k in folds if not os.path.exists(os.path.join(det, f"result_fold{k}.csv"))]
    if miss:
        print(f"{cond}: folds {miss} missing; result_all.csv NOT written")
        return False
    with open(os.path.join(det, "result_all.csv"), "w", newline="") as fo:
        for i, k in enumerate(folds):
            lines = open(os.path.join(det, f"result_fold{k}.csv")).readlines()
            fo.writelines(lines if i == 0 else lines[1:])
    open(os.path.join(det, "seriesuids.csv"), "w").write("\n".join(s["uid"] for s in scans) + "\n")
    return True


def analyse(a, mz, meta):
    series, fold_of = load_scans()
    ann, exc = load_annotations()
    per = load_per(sorted(set(C0.values()) | set(C1.values())), series, ann, exc)
    if not all(c in per for c in list(C0.values()) + list(C1.values())):
        stop("some conditions have no result_all.csv yet")
    info = json.load(open(os.path.join(STEP4, C1["M5"], "generation_info.json")))
    done = set(info)
    low = [s for s in series if low_stratum(s, mz) and s in done]
    strata = {"<=150 HU": low}
    if all(s in done for s in series):
        strata.update({"all": series, ">150 HU": [s for s in series if not low_stratum(s, mz)],
                       "BONE": [s for s in series if kernel_bone(meta, s)],
                       "others": [s for s in series if not kernel_bone(meta, s)]})
    conv = {"C0": C0, "C1": C1}
    contr = {"M2-M5": [("M2", 1), ("M5", -1)], "M4-M5": [("M4", 1), ("M5", -1)], "A_NPS (M4-M2)": [("M4", 1), ("M2", -1)]}
    R = {"bootstrap": a.bootstrap, "seed": 4, "strata": {}}
    for sname, scans in strata.items():
        reps = patient_resamples(scans, a.bootstrap, seed=4)
        out = {"n_scans": len(scans)}

        def cpm(cname, sc):
            return cpm_of(per[cname], sc)

        for m in ("M2", "M4", "M5"):
            f = lambda sc, m=m: cpm(C1[m], sc) - cpm(C0[m], sc)  # noqa: E731
            out[f"{m}: C1 - C0"] = {"estimate": f(scans), "CI95": ci([f(p) for p in reps]),
                                    "CPM_C0": cpm(C0[m], scans), "CPM_C1": cpm(C1[m], scans)}
        for cn, spec in contr.items():
            for cv in ("C0", "C1"):
                f = lambda sc, spec=spec, cv=cv: sum(w * cpm(conv[cv][m], sc) for m, w in spec)  # noqa: E731
                out[f"{cn} | {cv}"] = {"estimate": f(scans), "CI95": ci([f(p) for p in reps])}
            g = lambda sc, spec=spec: sum(w * (cpm(C1[m], sc) - cpm(C0[m], sc)) for m, w in spec)  # noqa: E731
            out[f"{cn} | C1 - C0"] = {"estimate": g(scans), "CI95": ci([g(p) for p in reps])}
        R["strata"][sname] = out
        print(f"\n== {sname} ({len(scans)} scans)")
        for k, v in out.items():
            if isinstance(v, dict):
                print(f"   {k:24s} {v['estimate']:+.4f} [{v['CI95'][0]:+.4f}; {v['CI95'][1]:+.4f}]")
    od = os.path.join(OUT1, "ec2_convention")
    os.makedirs(od, exist_ok=True)
    json.dump(R, open(os.path.join(od, "ec2_summary.json"), "w"), indent=1)
    print(f"\nwritten: {od}/ec2_summary.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-scans", type=int, default=0)
    ap.add_argument("--no-detection", action="store_true")
    ap.add_argument("--analysis", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    mz, meta = a5a()
    if a.analysis:
        analyse(a, mz, meta)
        return
    import SimpleITK as sitk
    import torch
    from noise_simulator import NoiseSimulator, merge_config
    sys.path.insert(0, P2)
    from compare_with_mayo import masks
    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    aud = json.load(open(os.path.join(OUT1, "r3_factorial", "audit_ceiling_a.json")))
    scans = [s for s in all_scans() if a.all or low_stratum(s["uid"], mz)]
    print(f"E-C2: {len(scans)} scans ({'all' if a.all else '<= 150 HU'}); conditions {list(C1.values())}", flush=True)
    t_all = time.time()
    for k in a.folds:
        part = [s for s in scans if int(s["fold"]) == k]
        if a.max_scans:
            part = part[: a.max_scans]
        if all(os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")) for c in C1.values()):
            print(f"== fold {k}: done", flush=True)
            continue
        t0 = time.time()
        print(f"\n== fold {k}: {len(part)} scans", flush=True)
        infos = {}
        for c in C1.values():
            os.makedirs(os.path.join(STEP4, c, "native"), exist_ok=True)
            ip = os.path.join(STEP4, c, "generation_info.json")
            infos[c] = json.load(open(ip)) if os.path.exists(ip) else {}
        for i, s in enumerate(part, 1):
            uid = s["uid"]
            done = [os.path.exists(os.path.join(STEP4, c, "resampled", uid, uid + ".nii.gz"))
                    or os.path.exists(os.path.join(STEP4, c, "native", uid + ".mhd"))
                    or os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")) for c in C1.values()]
            if all(done):
                continue
            t1 = time.time()
            ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
            vol = sitk.GetArrayFromImage(ref).astype(np.float32)
            sx, sy, _ = ref.GetSpacing()
            fp = e2_fraction(uid, mz)
            sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
            raw, _ = generate_m1_m4(sim, vol, fp, sinos, calib["I0"], sx, sy, stable(uid, "FACT", "a"),
                                     models=("M2", "M4"))
            floor = sim.cfg.get("output_floor_hu")
            sim.cfg["output_floor_hu"] = None
            try:
                raw["M5"] = sim.add_noise(vol, sinos, calib["I0"], F10, sx, sy, stable(uid, "pas3", F10)) - vol
            finally:
                sim.cfg["output_floor_hu"] = floor
            del sinos
            tissue, lung, _, _ = masks(vol)
            bad = []
            for m in ("M2", "M4", "M5"):
                for reg, msk in (("lung", lung), ("tissue", tissue)):
                    r, r0 = region_stats(raw[m], vol, sim, msk), ((aud.get(uid) or {}).get(m) or {}).get(reg)
                    if r is not None and r0 is not None and abs(r["sd_before"] / r0["sd_before"] - 1.0) > TOL_REL:
                        bad.append(f"{m} {reg} {r['sd_before']:.3f} vs {r0['sd_before']:.3f}")
            if uid not in aud:
                bad.append("no R3a audit record")
            if bad:
                stop(f"{uid}: the noise does not reproduce R3a: {bad}")
            line = []
            for (m, c), d in zip(C1.items(), done):
                img = finish_nofloor(sim, vol, raw[m])
                below = float(np.mean(img[lung] < -1024.0)) if lung.any() else float("nan")
                infos[c][uid] = {"model": m, "seed": int(stable(uid, "pas3", F10) if m == "M5"
                                                         else stable(uid, "FACT", "a")),
                                 "f_E2": fp, "lung_below_-1024": below, "min_hu": float(img.min())}
                if not d:
                    write_like(img, ref, os.path.join(STEP4, c, "native", uid + ".mhd"), sitk)
                line.append(f"{m} lung < -1024: {100 * below:.1f} %")
                del img
            del vol, raw
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            for c in C1.values():
                json.dump(infos[c], open(os.path.join(STEP4, c, "generation_info.json"), "w"), indent=1)
            print(f"  [{i}/{len(part)}] {uid[-12:]} " + " | ".join(line) + f" | check OK | {time.time() - t1:.0f} s",
                  flush=True)
        if a.no_detection:
            print("(--no-detection: the volumes stay in native/; delete them by hand after the trial)")
            continue
        for c in C1.values():
            if not os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")):
                resample_detect_fold(c, part, k)
        print(f"== fold {k} done in {(time.time() - t0) / 60:.0f} min", flush=True)
    if a.no_detection or a.max_scans or set(a.folds) != set(range(10)):
        return
    for c in C1.values():
        assemble_subset(c, scans)
    print(f"\nE-C2 generation + detection DONE in {(time.time() - t_all) / 3600:.1f} h; next: python "
          f"ec2_common_clipping.py --analysis")


if __name__ == "__main__":
    main()
