#!/usr/bin/env python3
"""A3: the operating threshold chosen on the internal validation of each fold (not on the test predictions).

The historical threshold 0.4263 is the score at which the 888 TEST predictions have exactly 1 FP/scan, i.e. it was
chosen on the test set. Here it is rebuilt without looking at the test set:
  1. for each fold k, model k (read-only) runs on the 40 INTERNAL VALIDATION scans of fold k ("val_internal" in
     datasplit_v4: 27 with nodules + 13 without, from the other 9 subsets; used only for epoch selection);
  2. "per_fold" threshold: the score at which the 40 scans have 1 FP/scan; "internal_pooled": the same criterion on all
     400 internal validation scans pooled (more stable);
  3. the thresholds are applied to the step-4 TEST predictions (original and 50/25/10 %): sensitivity, FP/scan, nodule
     fate, compared with the historical 0.4263.
Outputs: <results/step7/a3_threshold_per_fold>/thresholds.json, a3_results.json. The v4 models and predictions are untouched.

  python a3_threshold_per_fold.py                    # GPU, ~400 inferences, ~1-2 h
  python a3_threshold_per_fold.py --analysis-only     # if the inference is already done
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

from nodule_common import (A3_DIR, ANN, CFG, CONDS, MODELS, RESAMPLED_V4, SPLIT, THRESHOLD, T, fr, load_annotations,
                        load_candidates, load_scans, per_scan_all, uid_of)


def infer(entries, k, out_dir, tag):
    """Runs the fold-k model on `entries` with the tutorial scripts (as in the v4 evaluation). Returns the CSV."""
    out_csv = os.path.join(out_dir, f"{tag}.csv")
    if os.path.exists(out_csv):
        return out_csv
    lst = os.path.join(out_dir, f"{tag}_list.json")
    json.dump({"training": [], "validation": entries}, open(lst, "w"), indent=1)
    out_json = os.path.join(out_dir, f"{tag}.json")
    env = os.path.join(out_dir, f"{tag}_env.json")
    json.dump({"model_path": os.path.join(MODELS, f"model_luna16_fold{k}.pt"), "data_base_dir": RESAMPLED_V4 + "/",
               "data_list_file_path": lst, "result_list_file_path": out_json,
               "tfevent_path": os.path.join(out_dir, "tfevent")}, open(env, "w"), indent=1)
    with open(os.path.join(out_dir, f"{tag}.log"), "w") as lg:
        r = subprocess.run([sys.executable, "-u", "luna16_testing.py", "-e", env, "-c", CFG], cwd=T,
                           stdout=lg, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        return None
    subprocess.run([sys.executable, "luna16_post_combine_cross_fold_results.py", "-i", out_json, "-o", out_csv],
                   cwd=T, check=True)
    return out_csv


def concat(csvs, dst):
    with open(dst, "w", newline="") as fo:
        w = None
        for p in csvs:
            with open(p, newline="") as fi:
                rd = csv.reader(fi)
                head = next(rd)
                if w is None:
                    w = csv.writer(fo)
                    w.writerow(head)
                w.writerows(rd)


def run_fold(k):
    d = os.path.join(A3_DIR, f"fold{k}")
    os.makedirs(d, exist_ok=True)
    final = os.path.join(d, "val_internal.csv")
    if os.path.exists(final):
        print(f"== fold {k}: inference already done", flush=True)
        return final
    entries = json.load(open(os.path.join(SPLIT, f"dataset_fold{k}.json")))["val_internal"]
    miss = [e["image"] for e in entries if not os.path.exists(os.path.join(RESAMPLED_V4, e["image"]))]
    if miss:
        sys.exit(f"fold {k}: {len(miss)} volumes missing in {RESAMPLED_V4}, e.g. {miss[0]}")
    print(f"== fold {k}: {len(entries)} internal validation scans", flush=True)
    p = infer(entries, k, d, "all")
    if p is None:  # MONAI caches anchors between scans; if the order gives "cuda:0 and cpu", run one scan at a time
        print(f"   fold {k}: the batch run failed (see all.log); retrying scan by scan", flush=True)
        parts = []
        for i, e in enumerate(entries):
            q = infer([e], k, d, f"scan{i:02d}")
            if q is None:
                sys.exit(f"fold {k}: inference failed on {e['image']} (see scan{i:02d}.log)")
            parts.append(q)
        concat(parts, os.path.join(d, "all.csv"))
    os.replace(os.path.join(d, "all.csv"), final)
    open(os.path.join(d, "seriesuids.csv"), "w").write("\n".join(uid_of(e["image"]) for e in entries) + "\n")
    return final


def thr_at_fp(fp_scores, n_scans, target=1.0):
    """Score at which exactly target*n_scans FPs have score >= threshold (same definition as the historical one)."""
    fp = np.sort(np.asarray(fp_scores, float))[::-1]
    m = int(round(target * n_scans))
    if len(fp) == 0:
        return float("nan")
    return float(fp[min(m, len(fp)) - 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-only", action="store_true")
    ap.add_argument("--fp-target", type=float, default=1.0, help="FP/scan at which the threshold is chosen (default 1)")
    a = ap.parse_args()
    os.makedirs(A3_DIR, exist_ok=True)
    ann, exc = load_annotations()

    # 1-2. thresholds on the internal validation
    per_fold, pooled_fp, pooled_tp, n_pooled, info = {}, [], [], 0, {}
    for k in range(10):
        csv_k = os.path.join(A3_DIR, f"fold{k}", "val_internal.csv")
        if not a.analysis_only:
            csv_k = run_fold(k)
        if not os.path.exists(csv_k):
            sys.exit(f"missing {csv_k}: run without --analysis-only")
        series = [l.strip() for l in open(os.path.join(A3_DIR, f"fold{k}", "seriesuids.csv")) if l.strip()]
        cands = fr.read_rows(csv_k, ["coordX", "coordY", "coordZ", "probability"])
        tp, fp = [], []
        for s in series:
            t_, f_ = fr.per_scan_outcomes(ann.get(s, []), exc.get(s, []), cands.get(s, []))
            tp += t_
            fp += f_
        per_fold[k] = thr_at_fp(fp, len(series), a.fp_target)
        pooled_fp += fp
        pooled_tp += tp
        n_pooled += len(series)
        tp_a = np.asarray(tp)
        info[k] = {"n_scans": len(series), "n_nodules": len(tp), "n_fp_candidates": len(fp), "threshold": per_fold[k],
                   "sens_at_threshold": float(np.mean(tp_a >= per_fold[k])) if len(tp) else float("nan"),
                   "sens_at_0.4263": float(np.mean(tp_a >= THRESHOLD)) if len(tp) else float("nan"),
                   "fp_per_scan_at_0.4263": float(np.sum(np.asarray(fp) >= THRESHOLD) / len(series))}
    pooled = thr_at_fp(pooled_fp, n_pooled, a.fp_target)
    ptp = np.asarray(pooled_tp)
    thresholds = {"criterion": f"{a.fp_target:g} FP/scan on the internal validation (at the original dose)",
               "per_fold": {str(k): v for k, v in per_fold.items()}, "internal_pooled": pooled,
               "historical_chosen_per_test": THRESHOLD, "details_per_fold": {str(k): v for k, v in info.items()},
               "internal_pooled_details": {"n_scans": n_pooled, "n_nodules": len(ptp),
                                        "sens_at_threshold": float(np.mean(ptp >= pooled)),
                                        "sens_at_0.4263": float(np.mean(ptp >= THRESHOLD)),
                                        "fp_per_scan_at_0.4263": float(np.sum(np.asarray(pooled_fp) >= THRESHOLD)
                                                                       / n_pooled)}}
    json.dump(thresholds, open(os.path.join(A3_DIR, "thresholds.json"), "w"), indent=1)

    # 3. applied to the test predictions (888 scans)
    series, fold_of = load_scans()
    cands = {c: load_candidates(c) for c in CONDS}
    per = per_scan_all(series, ann, exc, cands)
    variants = {"fix_0.4263": lambda s: THRESHOLD, "per_fold": lambda s: per_fold[fold_of[s]],
                "internal_pooled": lambda s: pooled}
    res = {}
    for name, tf in variants.items():
        r = {}
        hit = {}
        for c in CONDS:
            hit[c] = {s: [v >= tf(s) for v in per[c][s][0]] for s in series}
            n_nod = sum(len(v) for v in hit[c].values())
            n_hit = sum(sum(v) for v in hit[c].values())
            n_fp = sum(sum(1 for v in per[c][s][1] if v >= tf(s)) for s in series)
            r[c] = {"sensitivity": n_hit / n_nod, "nodules_detected": n_hit, "n_nodules": n_nod,
                    "fp_per_scan": n_fp / len(series)}
        for c in CONDS[1:]:
            fate = {"kept": 0, "lost": 0, "recovered": 0, "missed_both": 0}
            for s in series:
                for x, y in zip(hit["original"][s], hit[c][s]):
                    fate["kept" if x and y else "lost" if x else "recovered" if y else "missed_both"] += 1
            r[c]["fate_vs_original"] = fate
        res[name] = r
    json.dump({"thresholds": thresholds, "per_test_888": res}, open(os.path.join(A3_DIR, "a3_results.json"), "w"), indent=1)

    print(f"\nTHRESHOLDS (chosen at {a.fp_target:g} FP/scan on the internal validation, NOT on test):")
    for k in range(10):
        print(f"  fold {k}: {per_fold[k]:.4f}  (internal val.: {info[k]['n_nodules']} nodules, {info[k]['n_fp_candidates']} FP candidates)")
    print(f"  pooled over the {n_pooled} internal scans: {pooled:.4f}   | historical (chosen on test): {THRESHOLD}")
    print("\nON TEST (888 scans):")
    for name, r in res.items():
        print(f"  [{name}]")
        for c in CONDS:
            x = r[c]
            extra = ""
            if "fate_vs_original" in x:
                f = x["fate_vs_original"]
                extra = f" | kept {f['kept']}, LOST {f['lost']}, recovered {f['recovered']}, missed {f['missed_both']}"
            print(f"    {c:9s} sens {x['sensitivity']:.4f} ({x['nodules_detected']}/{x['n_nodules']}), "
                  f"FP/scan {x['fp_per_scan']:.3f}{extra}")
    print(f"\nWritten: {A3_DIR}/thresholds.json, a3_results.json")


if __name__ == "__main__":
    main()
