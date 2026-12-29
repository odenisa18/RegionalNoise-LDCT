#!/usr/bin/env python3
"""A7: differences between the experiment conditions (E1, E2, E9, ...) per acquisition stratum, no new inference.

For each pair of conditions A vs B: CPM delta (B - A) with paired bootstrap 95 % CI over scans, overall and per
acquisition stratum (kernel BONE / other; measured simulated noise at 10 % <=150 / >150 HU, from A5a).
Official CPM (fast_cpm == the LUNA16 evaluator). Outputs: <rezultate/pas7/a7>/a7_straturi_experimente.json.

  python a7_strata_experiments.py          # CPU, ~10-20 min
"""
import argparse
import json
import os

import numpy as np

from nodule_common import PAS4, PAS5, PAS7, fast_cpm, fr, load_annotations, load_scans, pct

OUT = os.path.join(PAS7, "a7")
PAIRS = [("doza_10", "E1_sino_d10_s2"), ("doza_10", "E2_nps_d10"), ("doza_10", "E2_alb_d10"),
         ("E1_sino_d10_s2", "E2_nps_d10"), ("E1_sino_d10_s2", "E2_alb_d10"),
         ("original", "E9_sino_40mAs"), ("original", "E9_sino_20mAs"),
         # E5 / E2L (2 Dec 2026); skipped if not run yet
         ("doza_10", "E5_sino_d10_x092"), ("doza_10", "E5_sino_d10_x108"),
         ("doza_10", "E2L_nps_d10"), ("doza_10", "E2L_alb_d10"),
         ("E2_nps_d10", "E2L_nps_d10"), ("E2_alb_d10", "E2L_alb_d10"),
         ("E1_sino_d10_s2", "E2R_nps_d10_s2"), ("E1_sino_d10_s2", "E2R_alb_d10_s2"),
         # E2V (9 Dec 2026): image-domain noise with a local variance map; skipped if not run
         ("doza_10", "E2V_nps_d10"), ("E2_nps_d10", "E2V_nps_d10")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    series, _ = load_scans()
    ann, exc = load_annotations()
    conds = sorted({c for p in PAIRS for c in p})
    per = {}
    for c in conds:
        p = os.path.join(PAS4, c, "detectie", "result_all.csv")
        if not os.path.exists(p):
            print(f"(missing {p}: pairs with {c} are skipped)")
            continue
        cand = fr.read_rows(p, ["coordX", "coordY", "coordZ", "probability"])
        per[c] = {s: fr.per_scan_outcomes(ann.get(s, []), exc.get(s, []), cand.get(s, [])) for s in series}
    meta = json.load(open(os.path.join(PAS5, "metadate_dicom.json")))
    mz = json.load(open(os.path.join(PAS5, "zgomot_simulat_masurat.json")))["scanari"]
    bone = {s: str((meta.get(s) or {}).get("kernel", "")).upper() == "BONE" for s in series}
    hi = {s: mz.get(s, {}).get("sigma_d0.1", np.inf) > 150 for s in series}
    strata = {"toate": series,
              "kernel BONE": [s for s in series if bone[s]], "kernel altele": [s for s in series if not bone[s]],
              "zgomot 10% <=150 HU": [s for s in series if not hi[s]],
              "zgomot 10% >150 HU": [s for s in series if hi[s]]}

    def cpm(c, scans):
        return fast_cpm([x for s in scans for x in per[c][s][0]], [x for s in scans for x in per[c][s][1]], len(scans))

    rng = np.random.default_rng(7)
    R = {"bootstrap": a.bootstrap, "perechi": {}}
    for A, B in PAIRS:
        if A not in per or B not in per:
            continue
        res = {}
        for sname, scans in strata.items():
            idx = np.arange(len(scans))
            d = []
            for _ in range(a.bootstrap):
                pick = [scans[i] for i in rng.choice(idx, len(idx))]
                d.append(cpm(B, pick) - cpm(A, pick))
            res[sname] = {"n_scanari": len(scans), "CPM_A": cpm(A, scans), "CPM_B": cpm(B, scans),
                          "delta": cpm(B, scans) - cpm(A, scans), "IC95": [pct(d, 2.5), pct(d, 97.5)]}
        R["perechi"][f"{A} -> {B}"] = res
        print(f"\n[{A} -> {B}]")
        for sname, v in res.items():
            print(f"   {sname:20s} {v['n_scanari']:3d} scans: CPM {v['CPM_A']:.4f} -> {v['CPM_B']:.4f}  "
                  f"delta {v['delta']:+.4f} [{v['IC95'][0]:+.4f}; {v['IC95'][1]:+.4f}]")
    json.dump(R, open(os.path.join(OUT, "a7_straturi_experimente.json"), "w"), indent=1)
    print(f"\nWritten: {OUT}/a7_straturi_experimente.json")


if __name__ == "__main__":
    main()
