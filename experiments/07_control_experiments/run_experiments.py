#!/usr/bin/env python3
"""Step 9: control experiments (E1, E2, E2R, E9), with EXACTLY the step-4 chain.

  E1   a second noise realization at 10 % (another seed): how many nodules change status by chance and how much the
       CPM varies between realizations;                                        condition: E1_sino_d10_s2
  E2   noise generated directly in the image domain at the SAME level as our simulator (sigma measured in A5a), 10 %:
         - the scan's NPS texture (Divel & Pelc / PIDA family)                  condition: E2_nps_d10
         - white noise (negative control: wrong texture)                        condition: E2_white_d10
  E9   ABSOLUTE target dose: each scan brought to T mAs (f = T / original mAs); scans already at <= T mAs are left
       unchanged (original predictions used);                                  conditions: E9_sino_40mAs, E9_sino_20mAs
Per condition, fold by fold: noise on the native grid -> MONAI resampling (as v4) -> the fold's model -> only the
predictions are kept, volumes deleted. At the end: FROC/CPM on 888 and paired-bootstrap comparisons
(compare_conditions.py). Conditions are written next to step 4 (results/step4/<condition>). Resumable fold by fold.

  python run_experiments.py --exp E1            # GPU, ~5 h
  python run_experiments.py --exp E2            # ~6-8 h (2 conditions, no projection)
  python run_experiments.py --exp E9            # ~10-14 h (2 conditions)
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.normpath(os.path.join(HERE, "..", "03_luna16_detection"))
sys.path.insert(0, P3)
from common import PROJECT, CFG, CONFIG_NOISE, ORIG, SIM_DIR, T, stable  # noqa: E402

STEP4 = f"{PROJECT}/results/step4"
STEP5 = f"{PROJECT}/results/step5"
EXPS = {
    "E1": [{"cond": "E1_sino_d10_s2", "mod": "sino", "f": 0.1, "seed_tag": "E1s2"}],
    "E2": [{"cond": "E2_nps_d10", "mod": "nps", "f": 0.1, "seed_tag": "E2nps"},
           {"cond": "E2_white_d10", "mod": "white", "f": 0.1, "seed_tag": "E2alb"}],
    # E2R (fixed 2 Dec 2026, before running): replication of E2 with another noise realization, compared with E1 (the
    # second realization of our simulator). Confirmatory hypothesis: see PRESPECIFIED_RULES.md, section E2R.
    "E2R": [{"cond": "E2R_nps_d10_s2", "mod": "nps", "f": 0.1, "seed_tag": "E2nps_s2"},
            {"cond": "E2R_white_d10_s2", "mod": "white", "f": 0.1, "seed_tag": "E2alb_s2"}],
    "E9": [{"cond": "E9_sino_40mAs", "mod": "sino", "target_mas": 40.0, "seed_tag": "E9_40"},
           {"cond": "E9_sino_20mAs", "mod": "sino", "target_mas": 20.0, "seed_tag": "E9_20"}],
}
# comparisons made at the end (A vs B, paired bootstrap over scans)
COMPARE = {
    "E1": [("original", "E1_sino_d10_s2"), ("dose_10", "E1_sino_d10_s2")],
    "E2": [("original", "E2_nps_d10"), ("original", "E2_white_d10"), ("dose_10", "E2_nps_d10"), ("dose_10", "E2_white_d10")],
    "E2R": [("E1_sino_d10_s2", "E2R_nps_d10_s2"), ("E1_sino_d10_s2", "E2R_white_d10_s2"),
            ("original", "E2R_nps_d10_s2"), ("original", "E2R_white_d10_s2"),
            ("E2_nps_d10", "E2R_nps_d10_s2"), ("E2_white_d10", "E2R_white_d10_s2")],
    "E9": [("original", "E9_sino_40mAs"), ("original", "E9_sino_20mAs"), ("E9_sino_40mAs", "E9_sino_20mAs")],
}


def run(cmd, cwd=None):
    print("$ " + " ".join(os.path.basename(c) if i == 1 else str(c) for i, c in enumerate(cmd)), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def frac_for(spec, uid, meta, mz):
    """Dose fraction for a scan; None = the scan is left unchanged (original predictions used)."""
    if "target_mas" in spec:
        m = (meta.get(uid) or {}).get("exposure_mas")
        if not m or m <= spec["target_mas"]:
            return None
        return spec["target_mas"] / float(m)
    f = spec["f"]
    if spec["mod"] in ("nps", "white"):
        # same TOTAL noise as our simulator at dose f (measured in A5a):
        # the comparator adds sigma0*sqrt(1/f'-1); we need sqrt(sigma_f^2 - sigma0^2)  =>  f' = sigma0^2 / sigma_f^2
        r = mz.get(uid)
        if not r or not np.isfinite(r.get(f"sigma_d{f:g}", np.nan)) or not r.get("sigma_original"):
            return f  # no measurement: nominal (flagged in the log)
        return float(min(0.999, (r["sigma_original"] / r[f"sigma_d{f:g}"]) ** 2))
    return f


def write_like(arr, ref, path, sitk):
    out = sitk.GetImageFromArray(np.clip(np.rint(arr), -32768, 32767).astype(np.int16))
    out.CopyInformation(ref)
    sitk.WriteImage(out, path, useCompression=False)


def generate(spec, scans, fr_of, sim, out_root):
    import SimpleITK as sitk
    import torch
    c = os.path.join(out_root, spec["cond"])
    nat, res = os.path.join(c, "native"), os.path.join(c, "resampled")
    os.makedirs(nat, exist_ok=True)
    log = {}
    for i, s in enumerate(scans, 1):
        uid = s["uid"]
        if os.path.exists(os.path.join(res, uid, uid + ".nii.gz")) or os.path.exists(os.path.join(nat, uid + ".mhd")):
            continue
        t0 = time.time()
        ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
        vol = sitk.GetArrayFromImage(ref).astype(np.float32)
        sx, sy, _ = ref.GetSpacing()
        f = fr_of[uid]
        seed = stable(uid, spec["seed_tag"], round(f, 6))
        if spec["mod"] == "sino":
            sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
            noisy = sim.add_noise(vol, sinos, calib["I0"], f, sx, sy, seed)
            del sinos
        else:
            noisy = sim.add_noise_image_domain(vol, f, sx, sy, seed, texture=spec["mod"])
        write_like(noisy, ref, os.path.join(nat, uid + ".mhd"), sitk)
        log[uid] = {"f": f, "seed": int(seed)}
        del noisy, vol
        torch.cuda.empty_cache()
        print(f"  [{i}/{len(scans)}] {uid[-12:]} f={f:.4f} | {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(c, "generation_info.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(log)
    json.dump(old, open(p, "w"), indent=1)
    # resampling with the MONAI tutorial script (same configuration as v4)
    todo = [s["uid"] for s in scans if os.path.exists(os.path.join(nat, s["uid"] + ".mhd"))
            and not os.path.exists(os.path.join(res, s["uid"], s["uid"] + ".nii.gz"))]
    if todo:
        os.makedirs(res, exist_ok=True)
        lst = os.path.join(c, "list_resampling.json")
        json.dump({"training": [{"box": [], "image": f"{u}.mhd", "label": []} for u in todo], "validation": []},
                  open(lst, "w"), indent=1)
        env = os.path.join(c, "environment_prepare.json")
        json.dump({"orig_data_base_dir": nat + "/", "data_base_dir": res + "/", "data_list_file_path": lst},
                  open(env, "w"), indent=1)
        run([sys.executable, "luna16_prepare_images.py", "-e", env, "-c", CFG], cwd=T)
        for u in todo:
            for ext in (".mhd", ".raw"):
                if os.path.exists(os.path.join(nat, u + ext)):
                    os.remove(os.path.join(nat, u + ext))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=sorted(EXPS))
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--scan-list", default=os.path.join(STEP4, "selections", "all_888.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    sys.path.insert(0, SIM_DIR)
    from noise_simulator import NoiseSimulator, merge_config
    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    allscans = json.load(open(a.scan_list))["scans"]
    for s in allscans:
        s["fold"] = int(s["fold"])
    meta = json.load(open(os.path.join(STEP5, "metadata_dicom.json")))
    mz_p = os.path.join(STEP5, "noise_simulated_measured.json")
    mz = json.load(open(mz_p))["scans"] if os.path.exists(mz_p) else {}
    if a.exp in ("E2", "E2R") and not mz:
        sys.exit("E2 needs noise_simulated_measured.json (A5a) to match the noise level")
    py = sys.executable
    t_all = time.time()
    for spec in EXPS[a.exp]:
        cond = spec["cond"]
        det = os.path.join(STEP4, cond, "detection")
        os.makedirs(det, exist_ok=True)
        fr_of = {s["uid"]: frac_for(spec, s["uid"], meta, mz) for s in allscans}
        work = [s for s in allscans if fr_of[s["uid"]] is not None]
        untouched = [s["uid"] for s in allscans if fr_of[s["uid"]] is None]
        print(f"\n===== {cond}: {len(work)} scans with noise, {len(untouched)} unchanged (stay original)", flush=True)
        if work:
            fs = np.array([fr_of[s["uid"]] for s in work])
            print(f"      dose fraction: median {np.median(fs):.3f}, p10-p90 {np.percentile(fs, 10):.3f}-"
                  f"{np.percentile(fs, 90):.3f}", flush=True)
        sel_dir = os.path.join(STEP4, cond, "selections")
        os.makedirs(sel_dir, exist_ok=True)
        for k in a.folds:
            part = [s for s in work if s["fold"] == k]
            if not part or os.path.exists(os.path.join(det, f"result_fold{k}.csv")):
                print(f"== {cond} fold {k}: {'done' if part else 'nothing to do'}", flush=True)
                continue
            t0 = time.time()
            sel = os.path.join(sel_dir, f"fold{k}.json")
            json.dump({"scans": part}, open(sel, "w"))
            print(f"\n== {cond} fold {k}: {len(part)} scans", flush=True)
            generate(spec, part, fr_of, sim, STEP4)
            run([py, os.path.join(P3, "detect.py"), "--selection", sel, "--condition", cond, "--out", STEP4,
                 "--bootstrap", "0"])
            for s in part:
                shutil.rmtree(os.path.join(STEP4, cond, "resampled", s["uid"]), ignore_errors=True)
            print(f"== {cond} fold {k} finished in {(time.time() - t0) / 60:.0f} min", flush=True)
        if set(a.folds) != set(range(10)):
            continue
        # final predictions on 888: the generated ones + the originals for unchanged scans
        orig = os.path.join(STEP4, "original", "detection", "result_all.csv")
        keep_u = set(untouched)
        with open(os.path.join(det, "result_all.csv"), "w", newline="") as fo:
            w = csv.writer(fo)
            w.writerow(["seriesuid", "coordX", "coordY", "coordZ", "probability"])
            for k in range(10):
                p = os.path.join(det, f"result_fold{k}.csv")
                if os.path.exists(p):
                    with open(p, newline="") as fi:
                        rd = csv.reader(fi)
                        next(rd)
                        w.writerows(rd)
            with open(orig, newline="") as fi:
                rd = csv.DictReader(fi)
                for r in rd:
                    if r["seriesuid"] in keep_u:
                        w.writerow([r["seriesuid"], r["coordX"], r["coordY"], r["coordZ"], r["probability"]])
        open(os.path.join(det, "seriesuids.csv"), "w").write("\n".join(s["uid"] for s in allscans) + "\n")
        json.dump({"spec": spec, "n_with_noise": len(work), "unreached": untouched,
                   "fractions": {u: f for u, f in fr_of.items() if f is not None}},
                  open(os.path.join(STEP4, cond, "experiment_info.json"), "w"), indent=1)
    if set(a.folds) == set(range(10)):
        full = os.path.join(STEP4, "selections", "all_888.json")
        out_cmp = os.path.join(PROJECT, "results", "step9")
        os.makedirs(out_cmp, exist_ok=True)
        for x in {c for p in COMPARE[a.exp] for c in p} - {sp["cond"] for sp in EXPS[a.exp]}:  # reference conditions
            if not os.path.exists(os.path.join(out_cmp, x)):
                os.symlink(os.path.join(STEP4, x), os.path.join(out_cmp, x))
        for spec in EXPS[a.exp]:
            if not os.path.exists(os.path.join(out_cmp, spec["cond"])):
                os.symlink(os.path.join(STEP4, spec["cond"]), os.path.join(out_cmp, spec["cond"]))
        for A, B in COMPARE[a.exp]:
            run([py, os.path.join(P3, "compare_conditions.py"), "--selection", full, "--conditions", A, B,
                 "--out", out_cmp, "--bootstrap", str(a.bootstrap)])
    print(f"\n{a.exp} DONE in {(time.time() - t_all) / 3600:.1f} h -> comparisons in {PROJECT}/results/step9")


if __name__ == "__main__":
    main()
