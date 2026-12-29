#!/usr/bin/env python3
"""R10: confidence interval of the share of the M2 - M5 difference recovered by the local map, and M4 - M5 for each
realization. Predictions only (after R3 a and b); CPU, ~15 min.

Added 29 Dec 2026 at the request of the supervisor (descriptive, no decision rule). For each patient bootstrap
replicate b (the same patients for all conditions and both realizations, the whole FROC recomputed):
   R_b = [CPM_b(M4) - CPM_b(M2)] / [CPM_b(M5) - CPM_b(M2)],
with the CPMs averaged over the two factorial realizations (a: M5 = dose_10, b: M5 = E1_sino_d10_s2) before the
ratio, as in r7_main_effects.py; R is also given for each realization separately. 5000 replicates (seed 10). No
replicate is removed: the number of replicates whose denominator CPM(M5) - CPM(M2) is at most 0 or below 0.005 is
reported, together with the percentiles of R.
Also, per realization and for their mean: M2 - M5, M4 - M5 and A_NPS = M4 - M2; and the single-realization M4
(E2V_nps_d10, its own random field, not one of the factorial fields) against dose_10, with the same resamples.
Strata: <= 150 HU (main), all, > 150 HU.
Output: results/paper1/r10_recovery/r10_recovery.json

  python r10_recovery_bootstrap.py
"""
import argparse
import json
import os

import numpy as np

from revision_common import OUT1, a5a, ci, cpm_of, load_annotations, load_per, load_scans, patient_resamples, pct

NAME = {"M2": "M2_nps_global", "M4": "M4_nps_map"}
M5 = {"a": "dose_10", "b": "E1_sino_d10_s2"}
SINGLE_M4 = "E2V_nps_d10"
SMALL = 0.005


def cname(r, m):
    return M5[r] if m == "M5" else f"F{r}_{NAME[m]}"


def quantities(per, scans):
    c = {r: {m: cpm_of(per[cname(r, m)], scans) for m in ("M2", "M4", "M5")} for r in "ab"}
    out = {}
    for r in "ab":
        den = c[r]["M5"] - c[r]["M2"]
        out[f"R_{r}"] = (c[r]["M4"] - c[r]["M2"]) / den if den != 0 else float("nan")
        out[f"den_{r}"] = den
        out[f"M2-M5_{r}"] = c[r]["M2"] - c[r]["M5"]
        out[f"M4-M5_{r}"] = c[r]["M4"] - c[r]["M5"]
        out[f"A_NPS_{r}"] = c[r]["M4"] - c[r]["M2"]
    for k in ("M2-M5", "M4-M5", "A_NPS", "den"):
        out[f"{k}_mean"] = (out[f"{k}_a"] + out[f"{k}_b"]) / 2
    out["R_mean"] = out["A_NPS_mean"] / out["den_mean"] if out["den_mean"] != 0 else float("nan")
    out["R_average_of_ratios"] = (out["R_a"] + out["R_b"]) / 2
    out["M4single-M5a"] = cpm_of(per[SINGLE_M4], scans) - c["a"]["M5"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    out = os.path.join(OUT1, "r10_recovery")
    os.makedirs(out, exist_ok=True)
    series, _ = load_scans()
    ann, exc = load_annotations()
    mz, _ = a5a()
    conds = sorted({cname(r, m) for r in "ab" for m in ("M2", "M4", "M5")} | {SINGLE_M4})
    per = load_per(conds, series, ann, exc)
    missing = [c for c in conds if c not in per]
    if missing:
        raise SystemExit(f"missing predictions: {missing}")
    hi = {s: mz.get(s, {}).get("sigma_d0.1", np.inf) > 150 for s in series}
    strata = {"<=150 HU": [s for s in series if not hi[s]], "all": series, ">150 HU": [s for s in series if hi[s]]}
    R = {"bootstrap": a.bootstrap, "seed": a.seed, "unit": "patient", "small_denominator": SMALL, "strata": {}}
    for sname, scans in strata.items():
        est = quantities(per, scans)
        boot = {k: [] for k in est}
        for pick in patient_resamples(scans, a.bootstrap, seed=a.seed):
            b = quantities(per, pick)
            for k in est:
                boot[k].append(b[k])
        S = {"n_scans": len(scans)}
        for k in est:
            v = np.asarray(boot[k], float)
            S[k] = {"estimate": est[k], "CI95": ci(v), "p0.5_p99.5": [pct(v, 0.5), pct(v, 99.5)],
                    "n_nonfinite": int((~np.isfinite(v)).sum())}
        for r in ("a", "b", "mean"):
            d = np.asarray(boot[f"den_{r}"], float)
            S[f"denominator_{r}"] = {"n_le_0": int((d <= 0).sum()), "n_below_small": int((d < SMALL).sum()),
                                     "min": float(d.min()), "p2.5": pct(d, 2.5)}
        R["strata"][sname] = S
        print(f"\n== {sname} ({len(scans)} scans)", flush=True)
        for k in est:
            lo, up = S[k]["CI95"]
            print(f"   {k:22s} {est[k]:+.4f} [{lo:+.4f}; {up:+.4f}]", flush=True)
        for r in ("a", "b", "mean"):
            dd = S[f"denominator_{r}"]
            print(f"   denominator {r}: <=0 in {dd['n_le_0']}, < {SMALL} in {dd['n_below_small']} of {a.bootstrap} "
                  f"replicates (minimum {dd['min']:+.4f})", flush=True)
    json.dump(R, open(os.path.join(out, "r10_recovery.json"), "w"), indent=1)
    print(f"\nWritten: {out}/r10_recovery.json")


if __name__ == "__main__":
    main()
