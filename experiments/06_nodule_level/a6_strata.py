#!/usr/bin/env python3
"""A6: exact CPM delta per scan stratum (not exclusion), with paired bootstrap and an interaction test.

At 10 % of each scan's dose, GE scans with the BONE kernel and low mAs reach 450-1030 HU of noise. They are NOT
excluded (that would be post-hoc selection); the main result is decomposed into strata DEFINED BY ACQUISITION (not by
outcome): kernel BONE vs other; absolute target dose f x mAs >= 10 vs < 10 mAs; measured simulated noise (A5a) at
that dose <= 150 vs > 150 HU. Per stratum: CPM original, CPM at dose, CPM delta [paired bootstrap 95 % CI over scans],
plus delta(A) - delta(B) [95 % CI] = interaction. Official CPM (FROC on the stratum's scans, LUNA16 interpolation).
Labelled as a sensitivity analysis declared AFTER A2 (explanatory, not confirmatory).
Outputs: <results/step7/a6>/a6_strata.json.

  python a6_strata.py          # CPU, ~10-20 min
"""
import argparse
import json
import os

import numpy as np

from nodule_common import (CONDS, FRAC, STEP5, STEP7, fast_cpm, fr, load_annotations, load_candidates, load_scans, pct,
                        per_scan_all)

OUT = os.path.join(STEP7, "a6")


def cpm(per_c, scans):  # official CPM, vectorized (fast_cpm == froc_luna16)
    tp = [x for s in scans for x in per_c[s][0]]
    fp = [x for s in scans for x in per_c[s][1]]
    return fast_cpm(tp, fp, len(scans))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--noise-threshold", type=float, default=150.0, help="HU, for the simulated-noise stratum")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    series, _ = load_scans()
    ann, exc = load_annotations()
    per = per_scan_all(series, ann, exc, {c: load_candidates(c) for c in CONDS})
    meta = json.load(open(os.path.join(STEP5, "metadata_dicom.json")))
    mz_p = os.path.join(STEP5, "noise_simulated_measured.json")
    mz = json.load(open(mz_p))["scans"] if os.path.exists(mz_p) else {}

    def kernel_bone(s):
        return str((meta.get(s) or {}).get("kernel", "")).upper() == "BONE"

    def mas(s):
        return float((meta.get(s) or {}).get("exposure_mas") or np.nan)

    stratum_defs = {
        "kernel": lambda c: ({"BONE": [s for s in series if kernel_bone(s)],
                              "others": [s for s in series if not kernel_bone(s)]}),
        "dose_target": lambda c: ({">=10 mAs": [s for s in series if FRAC[c] * mas(s) >= 10],
                                  "<10 mAs": [s for s in series if FRAC[c] * mas(s) < 10]}),
    }
    if mz:
        stratum_defs["noise_simulated"] = lambda c: (
            {f"<={a.noise_threshold:g} HU": [s for s in series if mz.get(s, {}).get(f"sigma_d{FRAC[c]:g}", np.inf) <= a.noise_threshold],
             f">{a.noise_threshold:g} HU": [s for s in series if mz.get(s, {}).get(f"sigma_d{FRAC[c]:g}", np.inf) > a.noise_threshold]})
    rng = np.random.default_rng(5)
    R = {"bootstrap": a.bootstrap, "note": "strata defined by acquisition; sensitivity analysis declared after A2"}
    for sname, sdef in stratum_defs.items():
        R[sname] = {}
        for c in CONDS[1:]:
            groups = sdef(c)
            res, boots = {}, {}
            for g, scans in groups.items():
                if len(scans) < 20:
                    continue
                c0, c1 = cpm(per["original"], scans), cpm(per[c], scans)
                idx = np.arange(len(scans))
                d = []
                for _ in range(a.bootstrap):
                    pick = [scans[i] for i in rng.choice(idx, len(idx))]
                    d.append(cpm(per[c], pick) - cpm(per["original"], pick))
                boots[g] = np.asarray(d)
                res[g] = {"n_scans": len(scans), "n_nodules": sum(len(ann.get(s, [])) for s in scans),
                          "CPM_original": c0, "CPM_dose": c1, "delta_CPM": c1 - c0,
                          "CI95": [pct(d, 2.5), pct(d, 97.5)]}
            if len(boots) == 2:
                (g1, b1), (g2, b2) = boots.items()
                diff = b1 - b2  # independent bootstrap per stratum (disjoint scans)
                res["interaction"] = {"comparison": f"{g1} minus {g2}",
                                       "difference_delta": res[g1]["delta_CPM"] - res[g2]["delta_CPM"],
                                       "CI95": [pct(diff, 2.5), pct(diff, 97.5)]}
            R[sname][c] = res
    json.dump(R, open(os.path.join(OUT, "a6_strata.json"), "w"), indent=1)
    for sname in stratum_defs:
        print(f"\n[{sname}]")
        for c in CONDS[1:]:
            for g, v in R[sname][c].items():
                if g == "interaction":
                    print(f"   {c} interaction ({v['comparison']}): {v['difference_delta']:+.4f} "
                          f"[{v['CI95'][0]:+.4f}; {v['CI95'][1]:+.4f}]")
                else:
                    print(f"   {c} {g:12s} {v['n_scans']:3d} scans / {v['n_nodules']:4d} nodules: CPM "
                          f"{v['CPM_original']:.4f} -> {v['CPM_dose']:.4f}  delta {v['delta_CPM']:+.4f} "
                          f"[{v['CI95'][0]:+.4f}; {v['CI95'][1]:+.4f}]")
    print(f"\nWritten: {OUT}/a6_strata.json")


if __name__ == "__main__":
    main()
