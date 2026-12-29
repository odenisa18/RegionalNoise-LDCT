#!/usr/bin/env python3
"""R1: CPM / FROC audit. Existing predictions only; CPU, ~10-20 min.

The maximum false positives per scan are 5.30 at the original and 7.71 at 10 %: how is the sensitivity at 8 FP/scan
obtained? froc_luna16.sens_at = np.interp, as the official LUNA16 script: beyond the last point of the curve the
value is held CONSTANT (= the sensitivity with all candidates). So the 8 FP point (and 4 FP, if not reached) is not
measured but extended, and conditions with more candidates (high noise) reach further along the curve. Per condition:
  * candidates per scan (mean, median, max; scans at the detections_per_img = 100 cap);
  * minimum score (the detector's score_thresh, expected 0.02);
  * maximum FP per scan reached and the sensitivity there;
  * sensitivity at 0.125 / 0.25 / 0.5 / 1 / 2 / 4 / 8 FP, flagged "extrapolated" if target > max FP;
  * official CPM (7 points) and CPM_4 (0.125-4 FP only, points reached by ALL conditions; fixed before computing).
For the main pairs: official CPM delta and CPM_4 delta, patient bootstrap 95% CI (2000).
Rule (fixed 20 Dec 2026): if the sign or conclusion (CI contains / excludes 0) of a main pair changes between CPM and
CPM_4, it is reported in Results; otherwise one sentence in Methods + the table in the supplement.
Outputs: results/paper1/r1_audit_cpm/{audit_conditions.csv, audit_cpm.json}.

  python r1_cpm_audit.py
"""
import argparse
import csv
import json
import os

import numpy as np

from revision_common import OUT1, STEP4, ci, cpm_of, fr, load_annotations, load_scans, patient_resamples

CONDS = ["original", "dose_50", "dose_25", "dose_10", "E1_sino_d10_s2", "E2_nps_d10", "E2_white_d10",
         "E2R_nps_d10_s2", "E2R_white_d10_s2", "E2L_nps_d10", "E2L_white_d10", "E2V_nps_d10",
         "E5_sino_d10_x092", "E5_sino_d10_x108", "E9_sino_40mAs", "E9_sino_20mAs",
         "Fa_M1_white_global", "Fa_M2_nps_global", "Fa_M3_white_map", "Fa_M4_nps_map",
         "Fb_M1_white_global", "Fb_M2_nps_global", "Fb_M3_white_map", "Fb_M4_nps_map",
         "PIDA_global_d10", "PIDA_lung_d10"]
PAIRS = [("original", "dose_10"), ("dose_10", "E1_sino_d10_s2"), ("dose_10", "E2_nps_d10"),
         ("dose_10", "E2_white_d10"), ("E1_sino_d10_s2", "E2R_nps_d10_s2"), ("dose_10", "E2L_nps_d10"),
         ("dose_10", "E2V_nps_d10"), ("original", "E9_sino_40mAs"), ("original", "E9_sino_20mAs"),
         ("dose_10", "Fa_M3_white_map"), ("dose_10", "Fa_M4_nps_map"), ("dose_10", "PIDA_global_d10")]
TARGETS = list(getattr(fr, "FP_TARGETS", (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)))
T4 = [t for t in TARGETS if t <= 4.0]


def curve(per_c, scans):
    """Exactly fr.froc_from_scores (same thresholds, same points), vectorised as fast_cpm in nodule_common."""
    tp = np.asarray([x for s in scans for x in per_c[s][0]], float)
    fp = np.sort(np.asarray([x for s in scans for x in per_c[s][1]], float))
    thr = np.unique(np.concatenate([tp[tp > fr.MISSED_SCORE], fp]))[::-1]
    tps = np.sort(tp)
    f = np.concatenate([[0.0], (len(fp) - np.searchsorted(fp, thr, side="left")) / len(scans)])
    s_ = np.concatenate([[0.0], (len(tps) - np.searchsorted(tps, thr, side="left")) / max(len(tps), 1)])
    return f, s_


def sens(f, s_, targets):
    o = np.argsort(f, kind="stable")
    return [float(np.interp(t, f[o], s_[o])) for t in targets]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    out = os.path.join(OUT1, "r1_audit_cpm")
    os.makedirs(out, exist_ok=True)
    series, _ = load_scans()
    ann, exc = load_annotations()
    rows, per = [], {}
    for c in CONDS:
        p = os.path.join(STEP4, c, "detection", "result_all.csv")
        if not os.path.exists(p):
            print(f"(missing {c})")
            continue
        cand = fr.read_rows(p, ["coordX", "coordY", "coordZ", "probability"])
        per[c] = {s: fr.per_scan_outcomes(ann.get(s, []), exc.get(s, []), cand.get(s, [])) for s in series}
        n = np.array([len(cand.get(s, [])) for s in series])
        smin = min((x[3] for s in series for x in cand.get(s, [])), default=float("nan"))
        f, s_ = curve(per[c], series)
        fpmax = float(f.max())
        sv = sens(f, s_, TARGETS)
        r = {"condition": c, "cand_mean": float(n.mean()), "cand_median": float(np.median(n)), "cand_max": int(n.max()),
             "scans_at_ceiling_100": int((n >= 100).sum()), "score_min": float(smin), "FP_max_per_scan": fpmax,
             "sens_at_FP_max": float(s_[np.argmax(f)]), "CPM": float(np.mean(sv)), "CPM_4": float(np.mean(sv[:len(T4)]))}
        for t, v in zip(TARGETS, sv):
            r[f"sens@{t:g}"] = v
            r[f"extrapolated@{t:g}"] = bool(t > fpmax)
        r["check_CPM_official"] = bool(abs(r["CPM"] - cpm_of(per[c], series)) < 1e-9)
        rows.append(r)
        print(("" if r["check_CPM_official"] else "!! CPM DIFFERS FROM THE EVALUATOR !! ") +f"{c:18s} cand/scan {r['cand_mean']:5.2f} (max {r['cand_max']:3d}, at cap {r['scans_at_ceiling_100']}) "
              f"min score {smin:.3f} | FP max {fpmax:5.2f} | CPM {r['CPM']:.4f} CPM_4 {r['CPM_4']:.4f} | extrapolated: "
              + ",".join(f"{t:g}" for t in TARGETS if t > fpmax), flush=True)
    with open(os.path.join(out, "audit_conditions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    reps = patient_resamples(series, a.bootstrap, seed=20)
    res = {"note": "sens_at = np.interp on the FROC curve; beyond the largest FP reached the value is capped (as in the "
                   "official LUNA16 script). CPM_4 = mean sensitivity at 0.125-4 FP/scan. Patient bootstrap "
                   "(887 clusters), the same replicates for both conditions.",
           "bootstrap": a.bootstrap, "pairs": {}}
    for A, B in PAIRS:
        if A not in per or B not in per:
            continue
        d7, d4 = [], []
        for pick in reps:
            fa, sa = curve(per[A], pick)
            fb, sb = curve(per[B], pick)
            va, vb = sens(fa, sa, TARGETS), sens(fb, sb, TARGETS)
            d7.append(np.mean(vb) - np.mean(va))
            d4.append(np.mean(vb[:len(T4)]) - np.mean(va[:len(T4)]))
        ra = next(r for r in rows if r["condition"] == A)
        rb = next(r for r in rows if r["condition"] == B)
        x = {"delta_CPM": rb["CPM"] - ra["CPM"], "CI95_CPM": ci(d7),
             "delta_CPM_4": rb["CPM_4"] - ra["CPM_4"], "CI95_CPM_4": ci(d4)}
        x["conclusion_se_changes"] = bool((x["CI95_CPM"][1] < 0 or x["CI95_CPM"][0] > 0)
                                         != (x["CI95_CPM_4"][1] < 0 or x["CI95_CPM_4"][0] > 0)
                                         or np.sign(x["delta_CPM"]) != np.sign(x["delta_CPM_4"]))
        res["pairs"][f"{A} -> {B}"] = x
        print(f"  {A} -> {B}: dCPM {x['delta_CPM']:+.4f} [{x['CI95_CPM'][0]:+.4f}; {x['CI95_CPM'][1]:+.4f}] | dCPM_4 "
              f"{x['delta_CPM_4']:+.4f} [{x['CI95_CPM_4'][0]:+.4f}; {x['CI95_CPM_4'][1]:+.4f}]"
              + ("  <-- CONCLUSION CHANGES" if x["conclusion_se_changes"] else ""), flush=True)
    res["conditions"] = rows
    json.dump(res, open(os.path.join(out, "audit_cpm.json"), "w"), indent=1)
    print(f"\nWritten: {out}/audit_cpm.json and audit_conditions.csv")


if __name__ == "__main__":
    main()
