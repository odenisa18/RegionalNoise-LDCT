#!/usr/bin/env python3
"""R8: checks on existing result files, added 29 Dec 2026 in answer to a review (descriptive, no rule). CPU, seconds.

1. Clipping audit of the factorial design (realization a, 888 LUNA16 scans; audit_ceiling_a.json written by
   r3_factorial_luna16.py): per scan, the ORDINARY standard deviation of the added noise in the lung and soft-tissue
   masks, before and after the -1024 HU floor, for M1-M5 (every second slice, all voxels of the region). Reported as
   the median over scans (10th-90th percentiles) of
     lung SD Mk / lung SD M5 and tissue SD Mk / tissue SD M5 (before, after),
     lung SD / tissue SD of each model (before, after),
   plus the voxel fractions outside the detector window [-1024, 300] HU. Strata: all, other kernels, BONE.
   (The models were matched in tissue with the robust high-frequency estimator of the simulator, not with the
   ordinary SD; the per-slice ratio sigma_lung / sigma_tissue of r3 is a median of per-slice SDs.)
2. NPS curves of the Mayo validation (f7_curves.json written by f6_f7_mayo_figures.py; patients with a valid NPS for
   all models, as Fig. 4): peak of the median curve and its frequency, per-patient peak and integral relative to the
   Mayo reference, and the share of the NPS below 0.1 mm^-1.
Output: <out>/r8_checks.json

  python r8_clipping_nps_checks.py --audit <.../r3_factorial/audit_ceiling_a.json> --f7 <.../f6_f7/f7_curves.json>
      --out <dir>
"""
import argparse
import json
import os

import numpy as np

MODELS = ["M1", "M2", "M3", "M4", "M5"]
NPS_MODELS = ["Mayo", "M5", "M1", "M2", "M3", "M4", "PIDA_global"]
LOW_F = 0.1   # mm^-1


def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "n": int(v.size)}


def clipping(audit):
    def get(r, m, reg, key):
        x = (r.get(m) or {}).get(reg)
        return None if not x else x.get(key)

    def ratio(rows, a, b):
        return [a(r) / b(r) for r in rows if a(r) and b(r)]

    R = {}
    for sname, keep in (("all", lambda r: True), ("others", lambda r: not r["kernel_BONE"]),
                        ("BONE", lambda r: r["kernel_BONE"])):
        rows = [r for r in audit.values() if keep(r)]
        S = {"n_scans": len(rows)}
        for m in MODELS:
            o = {}
            for when in ("before", "after"):
                sd = f"sd_{when}"
                for reg in ("lung", "tissue"):
                    o[f"{reg}_vs_M5_{when}"] = q(ratio(rows, lambda r, reg=reg: get(r, m, reg, sd),
                                                       lambda r, reg=reg: get(r, "M5", reg, sd)))
                o[f"lung_per_tissue_{when}"] = q(ratio(rows, lambda r: get(r, m, "lung", sd),
                                                       lambda r: get(r, m, "tissue", sd)))
            o["tissue_above_300"] = q([get(r, m, "tissue", "fraction_above_300_detector") for r in rows])
            o["lung_below_-1024"] = q([get(r, m, "lung", "fraction_below_-1024_detector") for r in rows])
            S[m] = o
        R[sname] = S
    return R


def nps(f7):
    pats = sorted(f7)
    valid = [p for p in pats if all(len(f7[p][m]["nps"]) > 1 and np.isfinite(f7[p][m]["nps"]).all()
                                    for m in NPS_MODELS)]
    L = min(len(f7[p]["Mayo"]["nps_f"]) for p in valid)
    f = np.asarray(f7[valid[0]]["Mayo"]["nps_f"][:L])
    ref = np.array([f7[p]["Mayo"]["nps"][:L] for p in valid])
    R = {"n_patients": len(valid), "n_bins": int(L), "f_max": float(f[-1]), "low_f_limit": LOW_F, "models": {}}
    lo = f < LOW_F
    for m in NPS_MODELS:
        A = np.array([f7[p][m]["nps"][:L] for p in valid])
        med = np.median(A, 0)
        i = int(np.argmax(med))
        R["models"][m] = {"median_curve_peak": float(med[i]), "median_curve_peak_f": float(f[i]),
                          "peak_vs_mayo": q(A.max(1) / ref.max(1)),
                          "integral_vs_mayo": q(A.sum(1) / ref.sum(1)),
                          "share_below_low_f": q(A[:, lo].sum(1) / A.sum(1))}
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--f7", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {"clipping_audit_realization_a": clipping(json.load(open(a.audit))), "nps_mayo": nps(json.load(open(a.f7)))}
    for sname, S in R["clipping_audit_realization_a"].items():
        print(f"== clipping audit, {sname} ({S['n_scans']} scans): median (p10-p90)")
        for m in MODELS:
            o = S[m]
            f = lambda k: f"{o[k]['median']:.3f} ({o[k]['p10']:.3f}-{o[k]['p90']:.3f})"  # noqa: E731
            print(f"  {m}: lung/M5 {f('lung_vs_M5_before')} -> {f('lung_vs_M5_after')} | tissue/M5 "
                  f"{f('tissue_vs_M5_before')} | lung/tissue {f('lung_per_tissue_before')} -> "
                  f"{f('lung_per_tissue_after')}")
    N = R["nps_mayo"]
    print(f"== NPS, {N['n_patients']} Mayo patients")
    for m, o in N["models"].items():
        print(f"  {m:12s} median-curve peak {o['median_curve_peak']:8.0f} at {o['median_curve_peak_f']:.3f} mm^-1 | "
              f"peak/Mayo {o['peak_vs_mayo']['median']:.3f} | integral/Mayo {o['integral_vs_mayo']['median']:.3f} | "
              f"share < {LOW_F} mm^-1 {o['share_below_low_f']['median']:.3f}")
    json.dump(R, open(os.path.join(a.out, "r8_checks.json"), "w"), indent=1)
    print(f"Written: {a.out}/r8_checks.json")


if __name__ == "__main__":
    main()
