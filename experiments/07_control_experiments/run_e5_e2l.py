#!/usr/bin/env python3
"""E5 and E2L: two control experiments, with EXACTLY the step-4 chain (fixed 2 Dec 2026, before running).

  E5   sensitivity to the simulator error: the TOTAL noise at 10 % multiplied by 0.92 and 1.08 (on Mayo the simulator
       underestimates the tissue noise by ~8 %). The step-4 noise is reused EXACTLY (seed stable(uid, "pas3", 0.1));
       only the amplitude changes: added noise x k, k = sqrt((c^2 sigma_10^2 - sigma_0^2) / (sigma_10^2 - sigma_0^2)),
       sigmas measured in A5a.                               conditions: E5_sino_d10_x092, E5_sino_d10_x108
  E2L  the E2 comparators (image-domain NPS and white noise) with the LUNG noise equal to our simulator's, per scan
       (E2 matched the tissue noise). The E2 noise is reused EXACTLY (same seed); added noise x g,
       g = sigma_lung(M5) / sigma_lung(comparator), measured on the added noise with the lung mask of the Mayo
       validation (compare_with_mayo.masks: 2 px smoothed copy, -950..-600 HU, eroded 3 px; per-slice SD, median over
       slices with > 400 pixels).                            conditions: E2L_nps_d10, E2L_white_d10
The raw noise (without the -1024 HU floor) is obtained by disabling the floor; the floor is applied at the end
(sim._finish), as for all conditions. Checks: our tissue noise at 10 % must equal A5a (ratio 1.0000); for E5 the
obtained / target ratio must be ~c. Conditions are written next to step 4 (results/step4/<condition>), comparisons
in results/step9. One projection per scan serves all conditions. Resumable fold by fold.

  python run_e5_e2l.py --exp E5 E2L     # GPU, ~14-16 h (4 conditions)
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.normpath(os.path.join(HERE, "..", "03_luna16_detection"))
P2 = os.path.normpath(os.path.join(HERE, "..", "02_mayo_validation"))
P6 = os.path.normpath(os.path.join(HERE, "..", "..", "evaluation"))  # noise_measurement.py
sys.path.insert(0, P3)
from common import PROJECT, CFG, CONFIG_NOISE, ORIG, SIM_DIR, T, stable  # noqa: E402
from run_experiments import frac_for, run, write_like  # noqa: E402

STEP4, STEP5, STEP9 = f"{PROJECT}/results/step4", f"{PROJECT}/results/step5", f"{PROJECT}/results/step9"
F = 0.1
CONDS = {"E5": {"E5_sino_d10_x092": 0.92, "E5_sino_d10_x108": 1.08},
         "E2L": {"E2L_nps_d10": ("nps", "E2nps"), "E2L_white_d10": ("white", "E2alb")}}
COMPARE = {"E5": [("dose_10", "E5_sino_d10_x092"), ("dose_10", "E5_sino_d10_x108"),
                  ("original", "E5_sino_d10_x092"), ("original", "E5_sino_d10_x108")],
           "E2L": [("original", "E2L_nps_d10"), ("original", "E2L_white_d10"), ("dose_10", "E2L_nps_d10"),
                   ("dose_10", "E2L_white_d10"), ("E2_nps_d10", "E2L_nps_d10"), ("E2_white_d10", "E2L_white_d10")]}


def region_sigma(noise, mask):
    """SD of the added noise per slice (mask > 400 px), median over slices (as E3)."""
    v = [noise[z][mask[z]].std() for z in range(noise.shape[0]) if mask[z].sum() > 400]
    return float(np.median(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", required=True, choices=sorted(CONDS))
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import SimpleITK as sitk
    import torch
    sys.path.insert(0, SIM_DIR)
    sys.path.insert(0, P2)
    sys.path.insert(0, P6)
    from noise_simulator import NoiseSimulator, merge_config
    from compare_with_mayo import masks
    from noise_measurement import measure_noise_hu
    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    floor = sim.cfg.get("output_floor_hu")
    mz_p = os.path.join(STEP5, "noise_simulated_measured.json")
    if not os.path.exists(mz_p):
        sys.exit("missing noise_simulated_measured.json (A5a): E5 and E2L need the measured noise")
    mz = json.load(open(mz_p))["scans"]
    meta = json.load(open(os.path.join(STEP5, "metadata_dicom.json")))
    conds = {c: v for e in a.exp for c, v in CONDS[e].items()}
    allscans = json.load(open(os.path.join(STEP4, "selections", "all_888.json")))["scans"]
    for s in allscans:
        s["fold"] = int(s["fold"])
    py = sys.executable
    t_all = time.time()
    g_seen = {c: [] for c in conds if c.startswith("E2L")}

    def raw(fn):
        """Runs fn without the floor and returns the added noise (image - original)."""
        sim.cfg["output_floor_hu"] = None
        try:
            return fn()
        finally:
            sim.cfg["output_floor_hu"] = floor

    for k in a.folds:
        part = [s for s in allscans if s["fold"] == k]
        if not part:
            continue
        todo_c = {c: v for c, v in conds.items()
                  if not os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv"))}
        if not todo_c:
            print(f"== fold {k}: done", flush=True)
            continue
        t0 = time.time()
        print(f"\n== fold {k}: {len(part)} scans, conditions {list(todo_c)}", flush=True)
        for c in todo_c:
            os.makedirs(os.path.join(STEP4, c, "native"), exist_ok=True)
        info = {c: {} for c in todo_c}
        for i, s in enumerate(part, 1):
            uid = s["uid"]
            if all(os.path.exists(os.path.join(STEP4, c, "resampled", uid, uid + ".nii.gz"))
                   or os.path.exists(os.path.join(STEP4, c, "native", uid + ".mhd")) for c in todo_c):
                continue
            t1 = time.time()
            ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
            vol = sitk.GetArrayFromImage(ref).astype(np.float32)
            sx, sy, _ = ref.GetSpacing()
            r5 = mz.get(uid, {})
            s0, s10 = r5.get("sigma_original", np.nan), r5.get("sigma_d0.1", np.nan)
            sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
            n_sim = raw(lambda: sim.add_noise(vol, sinos, calib["I0"], F, sx, sy, stable(uid, "pas3", F))) - vol
            del sinos
            # check: our regenerated 10 % image = the step-4 one (same measured noise as A5a)
            chk = measure_noise_hu(sim._finish(vol, n_sim), sim) / s10 if np.isfinite(s10) else np.nan
            tissue, lung, _, _ = masks(vol)
            sl_sim, st_sim = region_sigma(n_sim, lung), region_sigma(n_sim, tissue)
            msg = []
            for c, v in todo_c.items():
                if c.startswith("E5"):
                    cc = v
                    ok = np.isfinite(s0) and np.isfinite(s10) and s10 > s0
                    kk = float(np.sqrt(max(cc * cc * s10 * s10 - s0 * s0, 0.0) / (s10 * s10 - s0 * s0))) if ok else cc
                    out = sim._finish(vol, kk * n_sim)
                    got = measure_noise_hu(out, sim)
                    info[c][uid] = {"c": cc, "k": kk, "sigma_10_a5a": s10, "sigma_obtained": got,
                                    "ratio_obtained_vs_10": got / s10 if np.isfinite(s10) else None,
                                    "check_10_vs_a5a": chk, "without_measurement_a5a": not ok}
                    msg.append(f"{c[-4:]} k={kk:.3f} -> {got / s10 if np.isfinite(s10) else float('nan'):.3f}")
                else:
                    tex, tag = v
                    fp = frac_for({"mod": tex, "f": F}, uid, meta, mz)  # EXACTLY the E2 fraction (same tissue noise)
                    n_c = raw(lambda: sim.add_noise_image_domain(vol, fp, sx, sy, stable(uid, tag, round(fp, 6)),
                                                                 texture=tex)) - vol
                    sl_c, st_c = region_sigma(n_c, lung), region_sigma(n_c, tissue)
                    g = sl_sim / sl_c if (np.isfinite(sl_sim) and np.isfinite(sl_c) and sl_c > 0) else np.nan
                    fallback = not np.isfinite(g)
                    if fallback:  # too little lung in the scan: median of the factors so far (flagged)
                        g = float(np.median(g_seen[c])) if g_seen[c] else 0.8
                    else:
                        g_seen[c].append(g)
                    out = sim._finish(vol, g * n_c)
                    info[c][uid] = {"f_E2": fp, "g": float(g), "fallback_lung": fallback,
                                    "sigma_lung_ours": sl_sim, "sigma_lung_comparator_E2": sl_c,
                                    "sigma_tissue_ours": st_sim, "sigma_tissue_comparator_E2": st_c,
                                    "sigma_tissue_after_ratio_ours": g * st_c / st_sim if st_sim > 0 else None,
                                    "check_10_vs_a5a": chk}
                    msg.append(f"{c[4:7]} g={g:.3f}{'*' if fallback else ''}")
                    del n_c
                write_like(out, ref, os.path.join(STEP4, c, "native", uid + ".mhd"), sitk)
                del out
            del vol, n_sim
            torch.cuda.empty_cache()
            print(f"  [{i}/{len(part)}] {uid[-12:]} check 10% {chk:.4f} | " + " | ".join(msg)
                  + f" | {time.time() - t1:.0f} s", flush=True)
        for c in todo_c:
            p = os.path.join(STEP4, c, "generation_info.json")
            old = json.load(open(p)) if os.path.exists(p) else {}
            old.update(info[c])
            json.dump(old, open(p, "w"), indent=1)
            nat, res = os.path.join(STEP4, c, "native"), os.path.join(STEP4, c, "resampled")
            todo = [s["uid"] for s in part if os.path.exists(os.path.join(nat, s["uid"] + ".mhd"))
                    and not os.path.exists(os.path.join(res, s["uid"], s["uid"] + ".nii.gz"))]
            if todo:
                os.makedirs(res, exist_ok=True)
                lst = os.path.join(STEP4, c, "list_resampling.json")
                json.dump({"training": [{"box": [], "image": f"{u}.mhd", "label": []} for u in todo], "validation": []},
                          open(lst, "w"), indent=1)
                env = os.path.join(STEP4, c, "environment_prepare.json")
                json.dump({"orig_data_base_dir": nat + "/", "data_base_dir": res + "/", "data_list_file_path": lst},
                          open(env, "w"), indent=1)
                run([py, "luna16_prepare_images.py", "-e", env, "-c", CFG], cwd=T)
                for u in todo:
                    for ext in (".mhd", ".raw"):
                        if os.path.exists(os.path.join(nat, u + ext)):
                            os.remove(os.path.join(nat, u + ext))
            sel_dir = os.path.join(STEP4, c, "selections")
            os.makedirs(sel_dir, exist_ok=True)
            sel = os.path.join(sel_dir, f"fold{k}.json")
            json.dump({"scans": part}, open(sel, "w"))
            run([py, os.path.join(P3, "detect.py"), "--selection", sel, "--condition", c, "--out", STEP4, "--bootstrap", "0"])
            for s in part:
                shutil.rmtree(os.path.join(res, s["uid"]), ignore_errors=True)
        print(f"== fold {k} finished in {(time.time() - t0) / 60:.0f} min", flush=True)
    if set(a.folds) != set(range(10)):
        return
    full = os.path.join(STEP4, "selections", "all_888.json")
    os.makedirs(STEP9, exist_ok=True)
    for c in conds:
        det = os.path.join(STEP4, c, "detection")
        with open(os.path.join(det, "result_all.csv"), "w", newline="") as fo:
            first = True
            for kk in range(10):
                p = os.path.join(det, f"result_fold{kk}.csv")
                if not os.path.exists(p):
                    continue
                with open(p) as fi:
                    lines = fi.readlines()
                fo.writelines(lines if first else lines[1:])
                first = False
        open(os.path.join(det, "seriesuids.csv"), "w").write("\n".join(s["uid"] for s in allscans) + "\n")
    # summary of the checks
    for c in conds:
        inf = json.load(open(os.path.join(STEP4, c, "generation_info.json")))
        v = np.array([x["check_10_vs_a5a"] for x in inf.values() if x["check_10_vs_a5a"] is not None], float)
        line = f"{c}: {len(inf)} scans | our noise at 10 % / A5a: median {np.nanmedian(v):.4f}, " \
               f"min {np.nanmin(v):.4f}, max {np.nanmax(v):.4f}"
        if c.startswith("E5"):
            r = np.array([x["ratio_obtained_vs_10"] for x in inf.values() if x["ratio_obtained_vs_10"]], float)
            line += f" | obtained noise / 10 %: median {np.nanmedian(r):.3f} (target {CONDS['E5'][c]})"
        else:
            g = np.array([x["g"] for x in inf.values()], float)
            t = np.array([x["sigma_tissue_after_ratio_ours"] for x in inf.values() if x["sigma_tissue_after_ratio_ours"]], float)
            line += (f" | g median {np.median(g):.3f} (p10-p90 {np.percentile(g, 10):.3f}-{np.percentile(g, 90):.3f}),"
                     f" fallback {sum(x['fallback_lung'] for x in inf.values())} | tissue noise / ours: median "
                     f"{np.nanmedian(t):.3f}")
        print(line, flush=True)
    needed = {x for e in a.exp for p in COMPARE[e] for x in p}
    for x in needed:
        if not os.path.exists(os.path.join(STEP9, x)):
            os.symlink(os.path.join(STEP4, x), os.path.join(STEP9, x))
    for e in a.exp:
        for A, B in COMPARE[e]:
            if not os.path.exists(os.path.join(STEP4, A, "detection", "result_all.csv")):
                print(f"(missing {A}: comparison {A} vs {B} skipped)")
                continue
            run([py, os.path.join(P3, "compare_conditions.py"), "--selection", full, "--conditions", A, B, "--out", STEP9,
                 "--bootstrap", str(a.bootstrap)])
    print(f"\n{' + '.join(a.exp)} DONE in {(time.time() - t_all) / 3600:.1f} h -> comparisons in {STEP9}")


if __name__ == "__main__":
    main()
