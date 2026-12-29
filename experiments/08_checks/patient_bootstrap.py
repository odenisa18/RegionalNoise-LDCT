#!/usr/bin/env python3
"""V2: does the CI of the CPM difference change if the bootstrap unit is the PATIENT?

compare_conditions.py resamples SCANS with replacement (2000 replicates, seed 0) and recomputes the whole FROC in each
replicate, with the same scans for both conditions. LUNA16 has 888 scans from 887 patients: only LIDC-IDRI-0332 has
two. The CIs are recomputed in two ways:
  * "scan": exactly as compare_conditions.py (must reproduce the published values -> check);
  * "patient": the two scans of patient 0332 are resampled together (887 clusters).
Needs the predictions, no GPU:   python patient_bootstrap.py   -> $NOISE_STUDY_HOME/project/results/step10/bootstrap_patient.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "03_luna16_detection"))
from common import ANN, PROJECT, DET_CODE  # noqa: E402

sys.path.insert(0, DET_CODE)
import froc_luna16 as fr  # noqa: E402

STEP4 = f"{PROJECT}/results/step4"
OUT = f"{PROJECT}/results/step10"
P0332 = ["1.3.6.1.4.1.14519.5.2.1.6279.6001.316900421002460665752357657094",
         "1.3.6.1.4.1.14519.5.2.1.6279.6001.159996104466052855396410079250"]
# the pairs of the paper (A, B); pairs without predictions are skipped
PAIRS = [("original", "dose_50"), ("original", "dose_25"), ("original", "dose_10"),
         ("dose_10", "E1_sino_d10_s2"), ("dose_10", "E2_nps_d10"), ("dose_10", "E2_white_d10"),
         ("original", "E9_sino_40mAs"), ("original", "E9_sino_20mAs"),
         ("dose_10", "D_redcnn_d10"), ("dose_10", "D_bilat_d10"),
         ("E1_sino_d10_s2", "E2R_nps_d10_s2"), ("E1_sino_d10_s2", "E2R_white_d10_s2"),
         ("dose_10", "E2L_nps_d10"), ("dose_10", "E2L_white_d10")]


def boot(per, A, B, clusters, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(clusters))
    d = []
    for _ in range(n):
        pick = [s for i in rng.choice(idx, size=len(idx), replace=True) for s in clusters[i]]
        cpm = []
        for c in (A, B):
            tp = [x for s in pick for x in per[c][s][0]]
            fp = [x for s in pick for x in per[c][s][1]]
            f, s_ = fr.froc_from_scores(tp, fp, len(pick))
            cpm.append(float(np.mean(fr.sens_at(f, s_))))
        d.append(cpm[1] - cpm[0])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    series = [s["uid"] for s in json.load(open(f"{STEP4}/selections/all_888.json"))["scans"]]
    ann = fr.read_rows(os.path.join(ANN, "annotations.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    exc = fr.read_rows(os.path.join(ANN, "annotations_excluded.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    by_scan = [[s] for s in series]
    pat = [[s] for s in series if s not in P0332] + [[s for s in P0332 if s in series]]
    conds = sorted({c for p in PAIRS for c in p})
    per, cpm = {}, {}
    for c in conds:
        p = os.path.join(STEP4, c, "detection", "result_all.csv")
        if not os.path.exists(p):
            continue
        cands = fr.read_rows(p, ["coordX", "coordY", "coordZ", "probability"])
        res, _, per[c] = fr.evaluate(ann, exc, cands, series, n_boot=0)
        cpm[c] = res["CPM"]
    out = {"n_scans": len(series), "n_clusters_patient": len(pat), "bootstrap": 2000, "pairs": {}}
    for A, B in PAIRS:
        if A not in per or B not in per:
            print(f"skipping {A} -> {B} (predictions missing)")
            continue
        ci_s, ci_p = boot(per, A, B, by_scan), boot(per, A, B, pat)
        out["pairs"][f"{A} -> {B}"] = {"delta_CPM": cpm[B] - cpm[A], "CI95_scan": ci_s, "CI95_patient": ci_p,
                                          "difference_ends_max": max(abs(ci_s[0] - ci_p[0]), abs(ci_s[1] - ci_p[1]))}
        pub = os.path.join(STEP4 if not B.startswith(("E", "D_")) else f"{PROJECT}/results/step9", f"comparison_{A}_vs_{B}.json")
        if B.startswith("D_"):
            pub = f"{PROJECT}/results/step6/comparison_{A}_vs_{B}.json"
        if os.path.exists(pub):
            ref = json.load(open(pub))["delta_CPM_95CI_paired_bootstrap"]
            out["pairs"][f"{A} -> {B}"]["CI95_published"] = ref
            out["pairs"][f"{A} -> {B}"]["reproduce_published"] = bool(np.allclose(ref, ci_s, atol=1e-9))
        r = out["pairs"][f"{A} -> {B}"]
        print(f"{A} -> {B}: dCPM {r['delta_CPM']:+.4f} | scan [{ci_s[0]:+.4f}; {ci_s[1]:+.4f}] | patient "
              f"[{ci_p[0]:+.4f}; {ci_p[1]:+.4f}] | reproduces published: {r.get('reproduce_published', '-')}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/bootstrap_patient.json", "w"), indent=1)
    print(f"\nWritten: {OUT}/bootstrap_patient.json")


if __name__ == "__main__":
    main()
