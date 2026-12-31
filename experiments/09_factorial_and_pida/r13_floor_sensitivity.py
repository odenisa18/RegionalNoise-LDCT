#!/usr/bin/env python3
"""R13 (30 Dec 2026, after a review): scans whose effective floor is below -1024 HU, and the main contrasts without them.

The floor of the simulator is min(-1024, lowest value of the original scan above -1500 HU), one value per scan, the same
for M1-M5. The minimum itself was not stored; a scan with a lower floor is recognized in the clipping audit (R3a), where
the share of lung voxels that would fall below -1024 HU exceeds the share that was changed by more than 0.2 percentage
points for at least one model (the 0.5 HU tolerance of the audit alone gives differences of about 0.1 points or less).
A scan whose floor is lower, but where this changes nothing in the lung, is not detected. Descriptive, post hoc.
Needs only the archived predictions (README, "Recomputing Table 5"); CPU, a few minutes.

  python r13_floor_sensitivity.py [--bootstrap 2000]
"""
import argparse
import json
import os

import numpy as np

from revision_common import a5a, ci, cpm_of, load_annotations, load_per, load_scans, patient_resamples
from r4_contrasts import CONTRASTS, cname

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "..", "results", "09_factorial_and_pida", "results", "paper1"))
MODELS = ("M1", "M2", "M3", "M4", "M5")
MARGIN_PP = 0.2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(RES, "r13_floor"))
    a = ap.parse_args()
    audit = json.load(open(os.path.join(RES, "r3_factorial", "audit_ceiling_a.json")))
    lower = {}
    for uid, r in audit.items():
        x = {m: [100 * r[m]["lung"]["fraction_below_-1024_detector"], 100 * r[m]["lung"]["fraction_capped"]]
             for m in MODELS if r[m]["lung"]}
        if any(below - clipped > MARGIN_PP for below, clipped in x.values()):
            lower[uid] = x
    series, _ = load_scans()
    ann, exc = load_annotations()
    mz, _ = a5a()
    per = load_per(sorted({cname(r, m) for r in "ab" for m in MODELS}), series, ann, exc)
    low = [s for s in series if mz.get(s, {}).get("sigma_d0.1", np.inf) <= 150]
    R = {"n_scans": len(audit), "margin_pp": MARGIN_PP, "n_lower_floor": len(lower),
         "n_lower_floor_unclipped": sum(all(c < 0.05 for _, c in x.values()) for x in lower.values()),
         "n_lower_floor_<=150": sum(s in lower for s in low), "bootstrap": a.bootstrap, "unit": "patient", "seed": 4,
         "contrasts_<=150": {}, "lung_pct_below_-1024_and_clipped": lower}

    def value(spec, scans):
        return float(np.mean([sum(w * cpm_of(per[cname(r, m)], scans) for m, w in spec) for r in "ab"]))

    kept = [s for s in low if s not in lower]
    picks = patient_resamples(kept, a.bootstrap, seed=4)
    for name in ("A_NPS (C4-C2)", "T_local (C4-C3)", "M2-M5", "M4-M5"):
        spec = CONTRASTS[name]
        R["contrasts_<=150"][name] = {"all": value(spec, low), "without": value(spec, kept),
                                      "without_CI95": ci([value(spec, p) for p in picks])}
    R["n_kept"] = len(kept)
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, "r13_floor.json"), "w"), indent=1)
    print({k: v for k, v in R.items() if not k.startswith("lung")})


if __name__ == "__main__":
    main()
