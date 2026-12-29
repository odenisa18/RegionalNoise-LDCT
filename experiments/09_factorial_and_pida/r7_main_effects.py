#!/usr/bin/env python3
"""R7: main effects of the 2 x 2 factorial design and the share of the M2 - M5 gap recovered by the local map.
Predictions only (after R3 a and b); CPU, ~5 min.

Added 29 Dec 2026, after R4, in answer to a review (descriptive, no rule). Same notation as r4_contrasts.py
(C1..C4 = M1..M4 of the same realization, M5 = the simulator of that realization):
   main_map     = (A_white + A_NPS) / 2 = ((C3 - C1) + (C4 - C2)) / 2    main effect of the local map
   main_texture = (T_unif + T_local) / 2 = ((C2 - C1) + (C4 - C3)) / 2   main effect of NPS texture
   share_recovered = A_NPS / (C5 - C2)     share of the M2 - M5 difference recovered by the map at NPS texture
   abs_texture_minus_abs_map = |main_texture| - |main_map|
Each quantity is computed per realization and averaged over the two (share: ratio of the averages); 95% CI by PATIENT
bootstrap with exactly the resamples of r4_contrasts.py (2000 replicates, seed 4, the same for all conditions and both
realizations), so A_NPS, T_local and Gamma reproduce r4_contrasts.json. Strata: all, <= 150 HU, > 150 HU.
Output: results/paper1/r7_main_effects/r7_main_effects.json

  python r7_main_effects.py
"""
import argparse
import json
import os

import numpy as np

from revision_common import OUT1, a5a, ci, cpm_of, load_annotations, load_per, load_scans, patient_resamples

NAME = {"M1": "M1_white_global", "M2": "M2_nps_global", "M3": "M3_white_map", "M4": "M4_nps_map"}
M5 = {"a": "dose_10", "b": "E1_sino_d10_s2"}
MODELS = ("M1", "M2", "M3", "M4", "M5")


def cname(r, m):
    return M5[r] if m == "M5" else f"F{r}_{NAME[m]}"


def quantities(per, scans):
    out = {}
    for r in "ab":
        c = {m: cpm_of(per[cname(r, m)], scans) for m in MODELS}
        out[r] = {"A_white": c["M3"] - c["M1"], "A_NPS": c["M4"] - c["M2"],
                  "T_unif": c["M2"] - c["M1"], "T_local": c["M4"] - c["M3"],
                  "Gamma": (c["M4"] - c["M2"]) - (c["M3"] - c["M1"]),
                  "main_map": ((c["M3"] - c["M1"]) + (c["M4"] - c["M2"])) / 2,
                  "main_texture": ((c["M2"] - c["M1"]) + (c["M4"] - c["M3"])) / 2,
                  "M1-M5": c["M1"] - c["M5"], "M2-M5": c["M2"] - c["M5"], "M4-M5": c["M4"] - c["M5"]}
    q = {k: (out["a"][k] + out["b"][k]) / 2 for k in out["a"]}
    q["share_recovered"] = q["A_NPS"] / -q["M2-M5"] if q["M2-M5"] != 0 else float("nan")
    q["abs_texture_minus_abs_map"] = abs(q["main_texture"]) - abs(q["main_map"])
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    out = os.path.join(OUT1, "r7_main_effects")
    os.makedirs(out, exist_ok=True)
    series, _ = load_scans()
    ann, exc = load_annotations()
    mz, _ = a5a()
    conds = sorted({cname(r, m) for r in "ab" for m in MODELS})
    per = load_per(conds, series, ann, exc)
    missing = [c for c in conds if c not in per]
    if missing:
        raise SystemExit(f"missing predictions: {missing}")
    hi = {s: mz.get(s, {}).get("sigma_d0.1", np.inf) > 150 for s in series}
    strata = {"all": series, "<=150 HU": [s for s in series if not hi[s]], ">150 HU": [s for s in series if hi[s]]}
    R = {"bootstrap": a.bootstrap, "seed": 4, "unit": "patient", "realizations": ["a", "b"], "strata": {}}
    for sname, scans in strata.items():
        est = quantities(per, scans)
        boot = {k: [] for k in est}
        for pick in patient_resamples(scans, a.bootstrap, seed=4):
            b = quantities(per, pick)
            for k in est:
                boot[k].append(b[k])
        R["strata"][sname] = {"n_scans": len(scans), **{k: {"estimate": est[k], "CI95": ci(boot[k])} for k in est}}
        print(f"\n== {sname} ({len(scans)} scans)", flush=True)
        for k in est:
            lo, up = ci(boot[k])
            print(f"   {k:28s} {est[k]:+.4f} [{lo:+.4f}; {up:+.4f}]", flush=True)
    json.dump(R, open(os.path.join(out, "r7_main_effects.json"), "w"), indent=1)
    print(f"\nWritten: {out}/r7_main_effects.json")


if __name__ == "__main__":
    main()
