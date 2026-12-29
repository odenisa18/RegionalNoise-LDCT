#!/usr/bin/env python3
"""Step 4: the detector on ALL 888 LUNA16 scans at 50 %, 25 % and 10 % dose (plus the original).

Uses the step-3 scripts. To save disk space it works FOLD BY FOLD (~89 scans): generate the doses for the fold's scans
(noise on the native grid + MONAI resampling), run the fold's detector on each dose (the model that did not see those
scans), keep only the predictions (small CSVs) and DELETE the resampled volumes (reproducible from the seed).
If the originals of a fold are not downloaded yet, it waits. Resumable: a fold with predictions for all doses is skipped.
The original is NOT recomputed: step 3 verified that our chain gives exactly the v4 evaluation predictions
(CPM 0.9318 on the same 50 scans), so the v4 predictions are used (result_v4/result_luna16_all.csv).
At the end: FROC/CPM on 888 scans per dose and the paired-bootstrap comparison with the original.

  python run_dose_levels.py      # GPU
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.join(HERE, "..", "03_luna16_detection")
sys.path.insert(0, P3)
from common import PROJECT, ORIG, T, cond_name  # noqa: E402

V4_CSV = os.path.join(T, "result_v4", "result_luna16_all.csv")


def run(cmd):
    print("$ " + " ".join(os.path.basename(c) if i == 1 else c for i, c in enumerate(cmd)), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doses", type=float, nargs="+", default=[0.5, 0.25, 0.1])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default=f"{PROJECT}/results/step4")
    ap.add_argument("--scan-list", default=os.path.join(P3, "download_list_888.json"))
    ap.add_argument("--wait-min", type=int, default=600, help="how long to wait for a fold download (minutes)")
    a = ap.parse_args()
    py = sys.executable
    allscans = json.load(open(a.scan_list))["scans"]
    if len(allscans) != 888:
        sys.exit(f"expected 888 scans in {a.scan_list}, found {len(allscans)}")
    sel_dir = os.path.join(a.out, "selections")
    os.makedirs(sel_dir, exist_ok=True)
    full = os.path.join(sel_dir, "all_888.json")
    json.dump({"scans": allscans}, open(full, "w"))
    t_all = time.time()

    for k in a.folds:
        scans = [s for s in allscans if s["fold"] == k]
        if all(os.path.exists(os.path.join(a.out, cond_name(f), "detection", f"result_fold{k}.csv")) for f in a.doses):
            print(f"== fold {k}: done, skipped", flush=True)
            continue
        waited = 0
        while True:
            miss = [s["uid"] for s in scans if not (os.path.exists(os.path.join(ORIG, s["uid"] + ".mhd"))
                                                   and os.path.exists(os.path.join(ORIG, s["uid"] + ".raw")))]
            if not miss:
                break
            if waited >= a.wait_min:
                sys.exit(f"fold {k}: {len(miss)} originals still missing after {waited} min; check the download")
            print(f"== fold {k}: waiting for the download ({len(miss)} originals missing), checking again in 10 min", flush=True)
            time.sleep(600)
            waited += 10
        t0 = time.time()
        sel = os.path.join(sel_dir, f"fold{k}.json")
        json.dump({"scans": scans}, open(sel, "w"))
        print(f"\n== fold {k}: {len(scans)} scans, doses {a.doses}", flush=True)
        run([py, os.path.join(P3, "generate_doses.py"), "--selection", sel, "--doses", *map(str, a.doses), "--out", a.out])
        for f in a.doses:
            run([py, os.path.join(P3, "detect.py"), "--selection", sel, "--condition", cond_name(f), "--out", a.out,
                 "--bootstrap", "0"])
        for f in a.doses:  # predictions are saved: the volumes can be deleted
            for s in scans:
                shutil.rmtree(os.path.join(a.out, cond_name(f), "resampled", s["uid"]), ignore_errors=True)
        print(f"== fold {k} finished in {(time.time() - t0) / 60:.0f} min", flush=True)

    # original = the v4 evaluation predictions (verified identical in step 3)
    od = os.path.join(a.out, "original", "detection")
    os.makedirs(od, exist_ok=True)
    shutil.copy(V4_CSV, os.path.join(od, "result_all.csv"))
    open(os.path.join(od, "seriesuids.csv"), "w").write("\n".join(s["uid"] for s in allscans) + "\n")
    if set(a.folds) != set(range(10)):
        print("only some folds: the final comparison runs when all 10 are done")
        return
    for f in a.doses:  # all per-fold CSVs exist: here they are only merged and FROC computed on 888
        run([py, os.path.join(P3, "detect.py"), "--selection", full, "--condition", cond_name(f), "--out", a.out])
    for f in a.doses:
        run([py, os.path.join(P3, "compare_conditions.py"), "--selection", full, "--conditions", "original", cond_name(f),
             "--out", a.out, "--bootstrap", "2000"])
    print(f"\nSTEP 4 DONE in {(time.time() - t_all) / 3600:.1f} h -> {a.out}")


if __name__ == "__main__":
    main()
