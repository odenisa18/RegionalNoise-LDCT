#!/usr/bin/env python3
"""
FROC evaluator for LUNA16, a faithful port of the logic of `noduleCADEvaluationLUNA16.py`
(the official script, evaluationScript.zip on Zenodo).

Official rules reproduced:
  - a candidate hits a nodule if dist^2 < (diameter/2)^2 (strict, radius = d/2, mm, world coordinates)
  - several candidates on the same nodule: the highest score = TP, the others are IGNORED (neither TP nor FP)
    (`doubleCandidatesIgnored`)
  - candidates hitting a lesion in annotations_excluded.csv are IGNORED (neither TP nor FP)
  - all other candidates = FP
  - nodules without any candidate = missed (sensitivity lost, score -inf)
  - FP/scan = number of FP / number of ALL evaluated scans (including those without nodules)
  - FROC curve over score thresholds; sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, 8 FP/scan by linear interpolation
    on the curve (np.interp, clamped at the ends); CPM = mean of the 7 values
  - 95% confidence interval by bootstrap over scans (default 1000 replicates)

Candidates (as LUNA16):   seriesuid,coordX,coordY,coordZ,probability
Annotations:              seriesuid,coordX,coordY,coordZ,diameter_mm

Usage:
  python froc_luna16.py --annotations annotations.csv --excluded annotations_excluded.csv \
      --candidates detections_luna16.csv --seriesuids scans_test.txt --out_dir out/ [--bootstrap 1000]

`--seriesuids` = file with one seriesuid per line = ALL evaluated scans (including those without nodules).
Without it, the scans listed in annotations.csv are used (the negatives are then NOT counted).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FP_TARGETS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
MISSED_SCORE = -1e9  # nodule without a candidate


UNKNOWN_DIAMETER_MM = 10.0  # official script: diameter < 0 (unknown, frequent in annotations_excluded.csv) -> 10 mm


def read_rows(path, value_cols):
    out = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vals = [float(r[c]) for c in value_cols]
            if value_cols[-1] == "diameter_mm" and vals[-1] < 0:
                vals[-1] = UNKNOWN_DIAMETER_MM
            out[r["seriesuid"].strip()].append(tuple(vals))
    return out


def per_scan_outcomes(annots, excluded, cands):
    """Returns (tp_scores, fp_scores, n_nodules) for ONE scan.
    tp_scores includes MISSED_SCORE for missed nodules (as the official script)."""
    cands = [c for c in cands]  # (x, y, z, p)
    alive = [True] * len(cands)

    # 1) match with the true nodules (first)
    matched = set()
    tp_scores = []
    for (x, y, z, d) in annots:
        r2 = (d / 2.0) ** 2
        hits = [i for i, (cx, cy, cz, _) in enumerate(cands)
                if (cx - x) ** 2 + (cy - y) ** 2 + (cz - z) ** 2 < r2]
        if hits:
            best = max(hits, key=lambda i: cands[i][3])
            tp_scores.append(cands[best][3])
            matched.update(hits)  # "duplicates" are ignored, not FP
        else:
            tp_scores.append(MISSED_SCORE)

    # 2) excluded lesions: remaining candidates (not matched to a true nodule) within their radius are ignored
    for (x, y, z, d) in excluded:
        r2 = (d / 2.0) ** 2
        for i, (cx, cy, cz, _) in enumerate(cands):
            if alive[i] and i not in matched and (cx - x) ** 2 + (cy - y) ** 2 + (cz - z) ** 2 < r2:
                alive[i] = False

    fp_scores = [cands[i][3] for i in range(len(cands)) if alive[i] and i not in matched]
    return tp_scores, fp_scores


def froc_from_scores(tp_scores, fp_scores, n_scans):
    """FROC curve: (fps, sens) with increasing fps. Tied scores enter as a single step."""
    tp = np.asarray(tp_scores, dtype=float)
    fp = np.asarray(fp_scores, dtype=float)
    n_nod = len(tp)
    if n_nod == 0:
        return np.array([0.0]), np.array([0.0])
    thr = np.unique(np.concatenate([tp[tp > MISSED_SCORE], fp]))[::-1]  # decreasing thresholds
    fps, sens = [0.0], [0.0]
    for t in thr:
        fps.append(np.sum(fp >= t) / n_scans)
        sens.append(np.sum(tp >= t) / n_nod)
    return np.asarray(fps), np.asarray(sens)


def sens_at(fps, sens, targets=FP_TARGETS):
    order = np.argsort(fps, kind="stable")
    return [float(np.interp(t, fps[order], sens[order])) for t in targets]


def evaluate(annotations, excluded, candidates, series, n_boot=1000, seed=0):
    per_scan = {}
    for s in series:
        per_scan[s] = per_scan_outcomes(annotations.get(s, []), excluded.get(s, []), candidates.get(s, []))
    tp = [x for s in series for x in per_scan[s][0]]
    fp = [x for s in series for x in per_scan[s][1]]
    fps, sens = froc_from_scores(tp, fp, len(series))
    s7 = sens_at(fps, sens)
    res = {
        "n_scans": len(series),
        "n_nodules": len(tp),
        "n_detected_nodules": int(sum(1 for x in tp if x > MISSED_SCORE)),
        "n_false_positive_candidates": len(fp),
        "sensitivity_at_fp_per_scan": dict(zip([str(t) for t in FP_TARGETS], s7)),
        "CPM": float(np.mean(s7)),
    }
    if n_boot:
        rng = np.random.default_rng(seed)
        cpms, sens_b = [], []
        idx = np.arange(len(series))
        for _ in range(n_boot):
            pick = rng.choice(idx, size=len(idx), replace=True)
            tpb = [x for i in pick for x in per_scan[series[i]][0]]
            fpb = [x for i in pick for x in per_scan[series[i]][1]]
            f, s = froc_from_scores(tpb, fpb, len(pick))
            v = sens_at(f, s)
            sens_b.append(v)
            cpms.append(float(np.mean(v)))
        sens_b = np.asarray(sens_b)
        res["CPM_95CI"] = [float(np.percentile(cpms, 2.5)), float(np.percentile(cpms, 97.5))]
        res["sensitivity_95CI"] = {
            str(t): [float(np.percentile(sens_b[:, k], 2.5)), float(np.percentile(sens_b[:, k], 97.5))]
            for k, t in enumerate(FP_TARGETS)
        }
    return res, (fps, sens), per_scan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--excluded", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--seriesuids", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()

    ann = read_rows(a.annotations, ["coordX", "coordY", "coordZ", "diameter_mm"])
    exc = read_rows(a.excluded, ["coordX", "coordY", "coordZ", "diameter_mm"])
    cand = read_rows(a.candidates, ["coordX", "coordY", "coordZ", "probability"])
    if a.seriesuids:
        series = [l.strip() for l in open(a.seriesuids, encoding="utf-8") if l.strip() and l.strip() != "seriesuids"]
    else:
        series = sorted(ann.keys())
        print("[WARN] --seriesuids missing: scans without nodules are NOT counted in FP/scan.")
    unknown = set(cand) - set(series)
    if unknown:
        print(f"[WARN] {len(unknown)} candidate seriesuids are not in the list of evaluated scans (ignored).")

    res, (fps, sens), per_scan = evaluate(ann, exc, cand, series, a.bootstrap)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "froc_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fp_per_scan", "sensitivity"])
        w.writerows(zip(fps.tolist(), sens.tolist()))
    with open(out / "froc_summary.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(out / "per_scan_fp.csv", "w", newline="") as f:  # FP on scans without nodules
        w = csv.writer(f)
        w.writerow(["seriesuid", "n_nodules", "n_tp", "n_fp"])
        for s in series:
            tps, fpl = per_scan[s]
            w.writerow([s, len(tps), sum(1 for x in tps if x > MISSED_SCORE), len(fpl)])
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
