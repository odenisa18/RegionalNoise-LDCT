#!/usr/bin/env python3
"""V3: table of the numbers in ALL comparatie_*.json files, for checking against the manuscript (CPU).

  python extract_numbers.py
For each comparison A -> B: CPM(B), dCPM [95% CI], sensitivity at 1/4 FP/scan, FP candidates, FP/scan at threshold,
nodules (kept / lost / recovered / missed in both) and the threshold used by compare_conditions.py.
Also writes rezultate/cifre_comparatii.csv. The numbers at threshold 0.4312 come from A9, not from here.
"""
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))  # experiments/
SOURCES = [
    "04_dose_levels/rezultate",
    "07_control_experiments/rezultate",
]


def main():
    rows = []
    for src in SOURCES:
        for p in sorted(glob.glob(os.path.join(ROOT, src, "comparatie_*.json"))):
            d = json.load(open(p))
            A, B = d["conditions"]
            b, ci, f = d[B], d["delta_CPM_95CI_paired_bootstrap"], d.get("nodule_fate_at_threshold", {})
            rows.append({"comparatie": f"{A} -> {B}", "CPM_B": round(b["CPM"], 4), "dCPM": round(d["delta_CPM"], 4),
                         "IC95_jos": round(ci[0], 4), "IC95_sus": round(ci[1], 4),
                         "sens_1/4FP": round(b["sensitivity_at_fp_per_scan"]["0.25"], 3),
                         "FP_candidati": b["n_false_positive_candidates"],
                         "FP_per_scan_prag": round(b["fp_per_scan_at_threshold"], 2),
                         "pastrati/pierduti/recuperati/ratati": f"{f.get('kept')}/{f.get('lost')}/{f.get('recovered')}/{f.get('missed_both')}",
                         "prag": d["threshold"], "fisier": os.path.relpath(p, ROOT)})
    os.makedirs(os.path.join(HERE, "rezultate"), exist_ok=True)
    out = os.path.join(HERE, "rezultate", "cifre_comparatii.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['comparatie']:40s} CPM {r['CPM_B']:.4f}  d {r['dCPM']:+.4f} [{r['IC95_jos']:+.4f}; {r['IC95_sus']:+.4f}]"
              f"  s1/4 {r['sens_1/4FP']:.3f}  FPc {r['FP_candidati']:5d}  FP/s {r['FP_per_scan_prag']:.2f}"
              f"  nodules {r['pastrati/pierduti/recuperati/ratati']}")
    print(f"\n{len(rows)} comparisons -> {out}")


if __name__ == "__main__":
    main()
