#!/usr/bin/env python3
"""R12: PIDA on the scans whose reconstruction kernel has an exact counterpart among the 26 DICaugment kernels.
Predictions only (after E2P.3 and R3); CPU, ~10 min. Added 29 Dec 2026 at the request of the supervisor
(descriptive, no rule).

PIDA reads the kernel from the DICOM header; scans without an equivalent received the 'standard' kernel
(pida_dicaugment.map_kernel, the same function used to generate the PIDA conditions). This analysis repeats the PIDA
comparison on the scans with an exact kernel only, with the same models and contrasts as Table 4:
   global PIDA - M5, lung-matched PIDA - M5           (PIDA_global_d10, PIDA_lung_d10 vs dose_10)
   M2 - M5, tissue matching                          (E2_nps_d10 vs dose_10)
   M2 - M5, factorial, mean of the two realizations  (F<r>_M2_nps_global vs dose_10 / E1_sino_d10_s2)
95% CI by patient bootstrap (2000 replicates, seed 4, the same resamples for all conditions). Strata: all, <= 150 HU,
> 150 HU, each restricted to the exact-kernel scans; the full cohort is repeated for reference.
Output: results/paper1/r12_pida_kernels/r12_pida_kernels.json

  python r12_pida_compatible_kernels.py
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

from revision_common import NOISE_MODELS, OUT1, a5a, ci, cpm_of, load_annotations, load_per, load_scans, patient_resamples

if NOISE_MODELS not in sys.path:
    sys.path.insert(0, NOISE_MODELS)
import pida_dicaugment as P  # noqa: E402

PAIRS = {"global PIDA - M5": [("PIDA_global_d10", "dose_10")],
         "lung-matched PIDA - M5": [("PIDA_lung_d10", "dose_10")],
         "M2 - M5, tissue matching": [("E2_nps_d10", "dose_10")],
         "M2 - M5, factorial (mean of 2)": [("Fa_M2_nps_global", "dose_10"), ("Fb_M2_nps_global", "E1_sino_d10_s2")]}


def quantities(per, scans):
    out = {}
    for name, pairs in PAIRS.items():
        out[name] = float(np.mean([cpm_of(per[a], scans) - cpm_of(per[b], scans) for a, b in pairs]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    out = os.path.join(OUT1, "r12_pida_kernels")
    os.makedirs(out, exist_ok=True)
    series, _ = load_scans()
    ann, exc = load_annotations()
    mz, meta = a5a()
    conds = sorted({c for pairs in PAIRS.values() for p in pairs for c in p})
    per = load_per(conds, series, ann, exc)
    missing = [c for c in conds if c not in per]
    if missing:
        raise SystemExit(f"missing predictions: {missing}")
    mapped = {s: P.map_kernel((meta.get(s) or {}).get("kernel")) for s in series}
    exact = {s: mapped[s][1] for s in series}
    hi = {s: mz.get(s, {}).get("sigma_d0.1", np.inf) > 150 for s in series}
    inexact_kernels = Counter(str((meta.get(s) or {}).get("kernel")) for s in series if not exact[s])
    strata = {"all, exact kernel": [s for s in series if exact[s]],
              "<=150 HU, exact kernel": [s for s in series if exact[s] and not hi[s]],
              ">150 HU, exact kernel": [s for s in series if exact[s] and hi[s]],
              "all, every scan": series,
              "<=150 HU, every scan": [s for s in series if not hi[s]]}
    R = {"bootstrap": a.bootstrap, "seed": 4, "unit": "patient", "n_exact": int(sum(exact.values())),
         "n_standard_fallback": int(sum(not v for v in exact.values())),
         "fallback_dicom_kernels": dict(inexact_kernels.most_common()),
         "n_fallback_by_stratum": {"<=150 HU": int(sum(1 for s in series if not exact[s] and not hi[s])),
                                   ">150 HU": int(sum(1 for s in series if not exact[s] and hi[s]))},
         "strata": {}}
    print(f"exact kernel: {R['n_exact']} scans; 'standard' fallback: {R['n_standard_fallback']} "
          f"({R['n_fallback_by_stratum']}); fallback DICOM kernels: {R['fallback_dicom_kernels']}", flush=True)
    for sname, scans in strata.items():
        n_nod = sum(len(ann.get(s, [])) for s in scans)
        est = quantities(per, scans)
        boot = {k: [] for k in est}
        for pick in patient_resamples(scans, a.bootstrap, seed=4):
            b = quantities(per, pick)
            for k in est:
                boot[k].append(b[k])
        R["strata"][sname] = {"n_scans": len(scans), "n_nodules": n_nod,
                              **{k: {"estimate": est[k], "CI95": ci(boot[k])} for k in est}}
        print(f"\n== {sname} ({len(scans)} scans, {n_nod} nodules)", flush=True)
        for k in est:
            lo, up = ci(boot[k])
            print(f"   {k:32s} {est[k]:+.4f} [{lo:+.4f}; {up:+.4f}]", flush=True)
    json.dump(R, open(os.path.join(out, "r12_pida_kernels.json"), "w"), indent=1)
    print(f"\nWritten: {out}/r12_pida_kernels.json")


if __name__ == "__main__":
    main()
