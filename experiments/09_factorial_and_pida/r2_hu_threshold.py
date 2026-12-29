#!/usr/bin/env python3
"""R2: how much does the result depend on the 150 HU cut-off of the main stratum? CPU, ~20-40 min.

The primary H1 stratum (simulated noise at 10 % <= 150 HU, A5a) was chosen after step 4. The same differences are
reported at 100 / 125 / 150 / 175 / 200 HU and on all scans. DESCRIPTIVE (sensitivity) analysis, no new hypothesis.
Notation: M5 = our simulator (doza_10; second realization E1), M2 = stationary NPS (E2 / E2R), M1 = white (E2),
M4 = NPS + local map (E2V), M3 = white + local map (after R3).
Pairs (B - A): M2 - M5, M4 - M5, M1 - M5, E2R NPS - E1, E2L NPS - M5 and, if present, the R3 pairs.
Patient bootstrap 95% CI (2000), same replicates for all conditions of a stratum.
Outputs: rezultate/art1/r2_prag_hu/r2_prag_hu.json (+ .csv for the sensitivity figure).

  python r2_hu_threshold.py
"""
import argparse
import csv
import json
import os

import numpy as np

from revision_common import OUT1, a5a, ci, cpm_of, load_annotations, load_per, load_scans, patient_resamples

PRAGURI = [100, 125, 150, 175, 200, None]   # None = all scans
PAIRS = [("doza_10", "E2_nps_d10", "M2 - M5"), ("doza_10", "E2V_nps_d10", "M4 - M5"),
         ("doza_10", "E2_alb_d10", "M1 - M5"), ("E1_sino_d10_s2", "E2R_nps_d10_s2", "M2 (E2R) - M5 (E1)"),
         ("doza_10", "E2L_nps_d10", "M2 plaman egalat (E2L) - M5"),
         ("doza_10", "Fa_M2_nps_stat", "R3a: M2 - M5"), ("doza_10", "Fa_M4_nps_harta", "R3a: M4 - M5"),
         ("doza_10", "Fa_M3_alb_harta", "R3a: M3 - M5"), ("E1_sino_d10_s2", "Fb_M2_nps_stat", "R3b: M2 - M5(E1)"),
         ("E1_sino_d10_s2", "Fb_M4_nps_harta", "R3b: M4 - M5(E1)"),
         ("doza_10", "PIDA_global_d10", "PIDA global - M5"), ("doza_10", "PIDA_plaman_d10", "PIDA plaman - M5")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    out = os.path.join(OUT1, "r2_prag_hu")
    os.makedirs(out, exist_ok=True)
    series, _ = load_scans()
    ann, exc = load_annotations()
    mz, _ = a5a()
    per = load_per(sorted({c for p in PAIRS for c in p[:2]}), series, ann, exc)
    sig = {s: mz.get(s, {}).get("sigma_d0.1", np.inf) for s in series}
    R, rows = {"bootstrap": a.bootstrap, "unitate_bootstrap": "pacient (887 de clustere)", "straturi": {}}, []
    for thr in PRAGURI:
        name = "toate" if thr is None else f"<= {thr} HU"
        scans = series if thr is None else [s for s in series if sig[s] <= thr]
        reps = patient_resamples(scans, a.bootstrap, seed=150 if thr is None else thr)
        R["straturi"][name] = {"n_scanari": len(scans), "perechi": {}}
        print(f"\n== {name}: {len(scans)} scans", flush=True)
        for A, B, lab in PAIRS:
            if A not in per or B not in per:
                continue
            d = [cpm_of(per[B], pick) - cpm_of(per[A], pick) for pick in reps]
            x = {"A": A, "B": B, "CPM_A": cpm_of(per[A], scans), "CPM_B": cpm_of(per[B], scans)}
            x["delta"] = x["CPM_B"] - x["CPM_A"]
            x["IC95"] = ci(d)
            R["straturi"][name]["perechi"][lab] = x
            rows.append({"strat": name, "n": len(scans), "pereche": lab, "delta": x["delta"], "ic_jos": x["IC95"][0],
                         "ic_sus": x["IC95"][1]})
            print(f"   {lab:30s} {x['delta']:+.4f} [{x['IC95'][0]:+.4f}; {x['IC95'][1]:+.4f}]", flush=True)
    json.dump(R, open(os.path.join(out, "r2_prag_hu.json"), "w"), indent=1)
    with open(os.path.join(out, "r2_prag_hu.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWritten: {out}/r2_prag_hu.json")


if __name__ == "__main__":
    main()
