#!/usr/bin/env python3
"""Runs the RetinaNet v4 detector on one condition (original / dose_10 ...), with EXACTLY the v4 evaluation scripts.

Each scan is analysed by the model of the fold whose test set contains it (the model that did NOT see it in training).
Per fold: test list = the selected scans of that fold (with annotated boxes, from datasplit_v4), luna16_testing.py ->
JSON -> luna16_post_combine_cross_fold_results.py -> CSV. The CSVs are then merged and FROC/CPM computed with
froc_luna16.py (same results as the official script). Everything is written to <out>/<condition>/detection/.

  python detect.py --selection selection_50.json --condition original      # GPU
  python detect.py --selection selection_50.json --condition dose_10
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

from common import ANN, CFG, DET_CODE, MODELS, OUT, T, fold_entries, load_selection, uid_of


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--condition", required=True, help="original, dose_50, dose_25, dose_10 ...")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    scans = load_selection(a.selection)
    c = os.path.join(a.out, a.condition)
    res_dir, det = os.path.join(c, "resampled"), os.path.join(c, "detection")
    os.makedirs(det, exist_ok=True)
    # volumes are needed only for folds not yet analysed (step 4 deletes them after detection)
    done = {k for k in range(10) if os.path.exists(os.path.join(det, f"result_fold{k}.csv"))}
    miss = [s["uid"] for s in scans if s["fold"] not in done
            and not os.path.exists(os.path.join(res_dir, s["uid"], s["uid"] + ".nii.gz"))]
    if miss:
        sys.exit(f"{len(miss)} resampled volumes missing in {res_dir} (run generate_doses.py), e.g. {miss[0]}")
    t0 = time.time()
    csvs = []
    for k in range(10):
        part = [s for s in scans if s["fold"] == k]
        if not part:
            continue
        # same order as the v4 evaluation: the MONAI detector caches anchors between scans (by volume shape),
        # and in another order they can stay on the CPU while the current scan is on the GPU ("cuda:0 and cpu")
        rank = {uid_of(e["image"]): i for i, e in enumerate(fold_entries(k))}
        part.sort(key=lambda s: rank.get(s["uid"], len(rank)))
        out_csv = os.path.join(det, f"result_fold{k}.csv")
        if not os.path.exists(out_csv):
            lst = os.path.join(det, f"list_fold{k}.json")
            json.dump({"training": [], "validation": [s["entry"] for s in part]}, open(lst, "w"), indent=1)
            env = os.path.join(det, f"environment_fold{k}.json")
            out_json = os.path.join(det, f"result_fold{k}.json")
            json.dump({"model_path": os.path.join(MODELS, f"model_luna16_fold{k}.pt"), "data_base_dir": res_dir + "/",
                       "data_list_file_path": lst, "result_list_file_path": out_json,
                       "tfevent_path": os.path.join(det, "tfevent")}, open(env, "w"), indent=1)
            print(f"== {a.condition}: fold {k}, {len(part)} scans", flush=True)
            with open(os.path.join(det, f"test_fold{k}.log"), "w") as lg:
                r = subprocess.run([sys.executable, "-u", "luna16_testing.py", "-e", env, "-c", CFG], cwd=T,
                                   stdout=lg, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                sys.exit(f"ERROR in inference, fold {k}: see {os.path.join(det, f'test_fold{k}.log')}")
            subprocess.run([sys.executable, "luna16_post_combine_cross_fold_results.py", "-i", out_json,
                            "-o", out_csv], cwd=T, check=True)
        csvs.append(out_csv)
    allc = os.path.join(det, "result_all.csv")
    with open(allc, "w", newline="") as fo:
        w = None
        for p in csvs:
            with open(p, newline="") as fi:
                rd = csv.reader(fi)
                head = next(rd)
                if w is None:
                    w = csv.writer(fo)
                    w.writerow(head)
                w.writerows(rd)
    sid = os.path.join(det, "seriesuids.csv")
    open(sid, "w").write("\n".join(s["uid"] for s in scans) + "\n")
    print(f"== FROC ({a.condition}, {len(scans)} scans)", flush=True)
    subprocess.run([sys.executable, os.path.join(DET_CODE, "froc_luna16.py"),
                    "--annotations", os.path.join(ANN, "annotations.csv"),
                    "--excluded", os.path.join(ANN, "annotations_excluded.csv"),
                    "--candidates", allc, "--seriesuids", sid, "--out-dir", os.path.join(det, "froc"),
                    "--bootstrap", str(a.bootstrap)], check=True, stdout=subprocess.DEVNULL)
    s = json.load(open(os.path.join(det, "froc", "froc_summary.json")))
    ci = s.get("CPM_95CI", [float("nan")] * 2)
    print(f"{a.condition}: CPM {s['CPM']:.3f} [95% CI {ci[0]:.3f}-{ci[1]:.3f}] | nodules found "
          f"{s['n_detected_nodules']}/{s['n_nodules']} | sens@1FP {s['sensitivity_at_fp_per_scan']['1.0']:.3f} | "
          f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
