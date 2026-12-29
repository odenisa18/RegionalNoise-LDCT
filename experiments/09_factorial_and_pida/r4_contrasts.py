#!/usr/bin/env python3
"""R4: factorial contrasts M1-M4 + the E2L - E2R contrast + operational analysis at the per-fold thresholds.
Predictions only (after R3 a and b); CPU, ~30-60 min.

Fixed 20 Dec 2026, BEFORE R3 ran. Notation (C1..C4 = M1..M4 of the same realization, same base field):
   A_alb   = C3 - C1   effect of the local map, white texture
   A_NPS   = C4 - C2   effect of the local map, NPS texture
   T_unif  = C2 - C1   effect of texture, uniform magnitude
   T_local = C4 - C3   effect of texture, local magnitude
   Gamma   = (C4 - C2) - (C3 - C1)   texture x magnitude interaction
   and vs the simulator: Mk - M5 (M5 = doza_10 for realization a, E1_sino_d10_s2 for b).
Main estimate = mean of the two realizations (each contrast per realization, then averaged); 95% CI by PATIENT
bootstrap (2000), the same resamples for all conditions and both realizations (paired). Each realization and their
difference are also reported. Strata: all, <= 150 HU, > 150 HU, BONE, other.

Interpretation rule (fixed now; E2 and E2V were already seen, so the expected direction is known: this is a
replication with new realizations and a common field, not an independent discovery):
  * main: A_NPS in the <= 150 HU stratum. CI > 0 -> regional magnitude explains the effect; CI contains 0 -> not
    supported, reported as such.
  * T_local in <= 150 HU: CI contains 0 and |T_local| < |A_NPS| -> "texture no longer matters once regional magnitude
    is right"; otherwise the remaining texture effect is described.
  * Gamma, M4 - M5 and M3 - M5: descriptive.
E2L - E2R contrast: [CPM(E2L NPS) - CPM(doza_10)] - [CPM(E2R NPS) - CPM(E1)], same resamples.
Operational analysis (thresholds fixed on the internal validation, A3): at the per-fold and pooled internal (0.4312)
thresholds, nodules kept / lost / recovered and FP/scan for each Mk vs M5.
Output: rezultate/art1/r4_contraste/r4_contraste.json

  python r4_contrasts.py
"""
import argparse
import json
import os

import numpy as np

from revision_common import (OUT1, a5a, ci, cpm_of, load_annotations, load_per, load_scans, load_thresholds,
                        patient_resamples, thr_for)

NUME = {"M1": "M1_alb_stat", "M2": "M2_nps_stat", "M3": "M3_alb_harta", "M4": "M4_nps_harta"}
M5 = {"a": "doza_10", "b": "E1_sino_d10_s2"}
CONTRASTE = {"A_alb (C3-C1)": [("M3", 1), ("M1", -1)], "A_NPS (C4-C2)": [("M4", 1), ("M2", -1)],
             "T_unif (C2-C1)": [("M2", 1), ("M1", -1)], "T_local (C4-C3)": [("M4", 1), ("M3", -1)],
             "Gamma": [("M4", 1), ("M2", -1), ("M3", -1), ("M1", 1)],
             "M1-M5": [("M1", 1), ("M5", -1)], "M2-M5": [("M2", 1), ("M5", -1)],
             "M3-M5": [("M3", 1), ("M5", -1)], "M4-M5": [("M4", 1), ("M5", -1)]}


def cname(r, m):
    return M5[r] if m == "M5" else f"F{r}_{NUME[m]}"


def fate(per, A, B, scans, thr, fold_of, ann):
    """Nodule fate at threshold (maximum score within the radius, as A9): kept / lost / recovered / missed in both."""
    f = {"pastrati": 0, "pierduti": 0, "recuperati": 0, "ratati_ambele": 0}
    fp = {A: 0, B: 0}
    for s in scans:
        t = thr_for(thr, fold_of[s])
        for j in range(len(ann.get(s, []))):
            x, y = per[A][s][0][j] >= t, per[B][s][0][j] >= t
            f["pastrati" if x and y else "pierduti" if x else "recuperati" if y else "ratati_ambele"] += 1
        for c in (A, B):
            fp[c] += sum(1 for v in per[c][s][1] if v >= t)
    f["FP_pe_scanare_A"], f["FP_pe_scanare_B"] = fp[A] / len(scans), fp[B] / len(scans)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    out = os.path.join(OUT1, "r4_contraste")
    os.makedirs(out, exist_ok=True)
    series, fold_of = load_scans()
    ann, exc = load_annotations()
    mz, meta = a5a()
    conds = sorted({cname(r, m) for r in "ab" for m in ("M1", "M2", "M3", "M4", "M5")}
                   | {"E2L_nps_d10", "E2R_nps_d10_s2"})
    per = load_per(conds, series, ann, exc)
    reps_ok = [r for r in "ab" if all(cname(r, m) in per for m in ("M1", "M2", "M3", "M4", "M5"))]
    print(f"complete realizations: {reps_ok or 'none'}", flush=True)
    hi = {s: mz.get(s, {}).get("sigma_d0.1", np.inf) > 150 for s in series}
    bone = {s: str((meta.get(s) or {}).get("kernel", "")).upper() == "BONE" for s in series}
    strata = {"toate": series, "<=150 HU": [s for s in series if not hi[s]], ">150 HU": [s for s in series if hi[s]],
              "BONE": [s for s in series if bone[s]], "altele": [s for s in series if not bone[s]]}
    R = {"bootstrap": a.bootstrap, "realizari": reps_ok, "factorial": {}, "E2L_minus_E2R": {}, "operational": {}}

    def contrast(r, spec, scans):
        return sum(w * cpm_of(per[cname(r, m)], scans) for m, w in spec)

    for sname, scans in strata.items():
        reps = patient_resamples(scans, a.bootstrap, seed=4)
        R["factorial"][sname] = {"n_scanari": len(scans)}
        print(f"\n== {sname} ({len(scans)} scans)", flush=True)
        if reps_ok:
            for cn, spec in CONTRASTE.items():
                est = {r: contrast(r, spec, scans) for r in reps_ok}
                boot = {r: [] for r in reps_ok}
                for pick in reps:
                    for r in reps_ok:
                        boot[r].append(contrast(r, spec, pick))
                mean_b = np.mean([boot[r] for r in reps_ok], axis=0)
                x = {"medie_realizari": float(np.mean(list(est.values()))), "IC95": ci(mean_b),
                     "pe_realizare": {r: {"estimare": est[r], "IC95": ci(boot[r])} for r in reps_ok}}
                if len(reps_ok) == 2:
                    x["diferenta_a_minus_b"] = est["a"] - est["b"]
                    x["IC95_diferenta_a_minus_b"] = ci(np.asarray(boot["a"]) - np.asarray(boot["b"]))
                R["factorial"][sname][cn] = x
                print(f"   {cn:16s} {x['medie_realizari']:+.4f} [{x['IC95'][0]:+.4f}; {x['IC95'][1]:+.4f}]  "
                      + " ".join(f"{r}: {est[r]:+.4f}" for r in reps_ok), flush=True)
        if {"E2L_nps_d10", "doza_10", "E2R_nps_d10_s2", "E1_sino_d10_s2"} <= set(per):
            def c2(sc):
                return (cpm_of(per["E2L_nps_d10"], sc) - cpm_of(per["doza_10"], sc)) - \
                       (cpm_of(per["E2R_nps_d10_s2"], sc) - cpm_of(per["E1_sino_d10_s2"], sc))
            d = [c2(p) for p in reps]
            R["E2L_minus_E2R"][sname] = {"estimare": c2(scans), "IC95": ci(d)}
            print(f"   E2L - E2R        {c2(scans):+.4f} [{ci(d)[0]:+.4f}; {ci(d)[1]:+.4f}]", flush=True)

    thr = load_thresholds()
    for tname in ("per_fold", "intern_comun"):
        if tname not in thr:
            print(f"(threshold {tname} missing: has A3 run?)")
            continue
        R["operational"][tname] = {}
        for r in reps_ok:
            for m in ("M1", "M2", "M3", "M4"):
                A, B = cname(r, "M5"), cname(r, m)
                for sname in ("toate", "<=150 HU"):
                    R["operational"][tname][f"{A} -> {B} | {sname}"] = fate(per, A, B, strata[sname], thr[tname],
                                                                           fold_of, ann)
        print(f"\nThreshold {tname}: nodules lost / recovered (all scans)")
        for k, v in R["operational"][tname].items():
            if k.endswith("| toate"):
                print(f"   {k:45s} lost {v['pierduti']:3d} recovered {v['recuperati']:3d} | FP/scan "
                      f"{v['FP_pe_scanare_A']:.2f} -> {v['FP_pe_scanare_B']:.2f}")
    json.dump(R, open(os.path.join(out, "r4_contraste.json"), "w"), indent=1)
    print(f"\nWritten: {out}/r4_contraste.json")


if __name__ == "__main__":
    main()
