#!/usr/bin/env python3
"""Compares the detector between two conditions (e.g. original vs dose_10) on the SAME scans:
  1. CPM and sensitivity at 1 FP/scan per condition (froc_luna16.py);
  2. CPM difference with a 95 % CI by PAIRED bootstrap over scans (same resampled scans for both, 10,000 replicates);
  3. fate of each nodule at the operating threshold (0.4263): kept / lost / recovered / missed in both;
  4. false alarms per scan at the same threshold.
Writes comparison_<a>_vs_<b>.json and .png in <out>.

  python compare_conditions.py --selection selection_50.json --conditions original dose_10
"""
import argparse
import json
import os
import sys

import numpy as np

from common import ANN, DET_CODE, OUT, THRESHOLD, load_selection

sys.path.insert(0, DET_CODE)
import froc_luna16 as fr  # noqa: E402


def nodule_hits(annots, cands, thr):
    """For each annotated nodule: True if a candidate with score >= thr falls within its radius (LUNA16 rule)."""
    out = []
    for (x, y, z, d) in annots:
        r2 = (d / 2.0) ** 2
        out.append(any(p >= thr and (cx - x) ** 2 + (cy - y) ** 2 + (cz - z) ** 2 < r2 for (cx, cy, cz, p) in cands))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--conditions", nargs=2, default=["original", "dose_10"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    a = ap.parse_args()
    series = [s["uid"] for s in load_selection(a.selection)]
    ann = fr.read_rows(os.path.join(ANN, "annotations.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    exc = fr.read_rows(os.path.join(ANN, "annotations_excluded.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    per, res, cands = {}, {}, {}
    for c in a.conditions:
        p = os.path.join(a.out, c, "detection", "result_all.csv")
        if not os.path.exists(p):
            sys.exit(f"missing {p}: run detect.py --condition {c}")
        cands[c] = fr.read_rows(p, ["coordX", "coordY", "coordZ", "probability"])
        res[c], _, per[c] = fr.evaluate(ann, exc, cands[c], series, n_boot=0)
        fp_thr = sum(sum(1 for v in per[c][s][1] if v >= a.threshold) for s in series) / len(series)
        res[c]["fp_per_scan_at_threshold"] = fp_thr
    A, B = a.conditions
    rng = np.random.default_rng(0)
    idx = np.arange(len(series))
    d = []
    for _ in range(a.bootstrap):
        pick = rng.choice(idx, size=len(idx), replace=True)
        cpm = []
        for c in (A, B):
            tp = [x for i in pick for x in per[c][series[i]][0]]
            fp = [x for i in pick for x in per[c][series[i]][1]]
            f, s = fr.froc_from_scores(tp, fp, len(pick))
            cpm.append(float(np.mean(fr.sens_at(f, s))))
        d.append(cpm[1] - cpm[0])
    d = np.asarray(d)
    fate = {"kept": 0, "lost": 0, "recovered": 0, "missed_both": 0}
    lost_list = []
    for s in series:
        ha = nodule_hits(ann.get(s, []), cands[A].get(s, []), a.threshold)
        hb = nodule_hits(ann.get(s, []), cands[B].get(s, []), a.threshold)
        for j, (x, y) in enumerate(zip(ha, hb)):
            k = "kept" if x and y else "lost" if x else "recovered" if y else "missed_both"
            fate[k] += 1
            if k == "lost":
                lost_list.append({"seriesuid": s, "nodule": j, "diameter_mm": ann[s][j][3]})
    summary = {"conditions": a.conditions, "n_scans": len(series), "threshold": a.threshold,
               A: res[A], B: res[B],
               "delta_CPM": float(res[B]["CPM"] - res[A]["CPM"]),
               "delta_CPM_95CI_paired_bootstrap": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
               "bootstrap_repeats": a.bootstrap, "nodule_fate_at_threshold": fate, "lost_nodules": lost_list}
    name = f"comparison_{A}_vs_{B}"
    json.dump(summary, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    ci = summary["delta_CPM_95CI_paired_bootstrap"]
    print(f"\n{len(series)} scans, {res[A]['n_nodules']} nodules")
    for c in (A, B):
        r = res[c]
        print(f"  {c:10s} CPM {r['CPM']:.3f} | sens@1FP {r['sensitivity_at_fp_per_scan']['1.0']:.3f} | "
              f"nodules found (any score) {r['n_detected_nodules']}/{r['n_nodules']} | "
              f"FP/scan at threshold {r['fp_per_scan_at_threshold']:.2f}")
    print(f"  CPM difference ({B} - {A}): {summary['delta_CPM']:+.3f} [paired 95% CI {ci[0]:+.3f}; {ci[1]:+.3f}] -> "
          + ("REAL difference (the interval excludes 0)" if ci[0] > 0 or ci[1] < 0 else
             f"not distinguishable from zero on {len(series)} scans"))
    print(f"  nodules at threshold {a.threshold}: kept {fate['kept']}, LOST {fate['lost']}, recovered "
          f"{fate['recovered']}, missed in both {fate['missed_both']}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        for c, col, ls in ((A, "#52514e", "-"), (B, "#2a78d6", "--")):
            tp = [x for s in series for x in per[c][s][0]]
            fp = [x for s in series for x in per[c][s][1]]
            f, s_ = fr.froc_from_scores(tp, fp, len(series))
            ax[0].plot(f, s_, color=col, ls=ls, lw=2, label=f"{c} (CPM {res[c]['CPM']:.3f})")
        ax[0].set(xscale="log", xlim=(0.1, 10), ylim=(0, 1), xlabel="false positives per scan",
                  ylabel="sensitivity", title="FROC curve")
        for t in fr.FP_TARGETS:
            ax[0].axvline(t, color="#e4e3df", lw=0.8, zorder=0)
        ax[0].legend(frameon=False, loc="lower right")
        labels = ["kept", "lost", "recovered", "missed in both"]
        vals = [fate["kept"], fate["lost"], fate["recovered"], fate["missed_both"]]
        ax[1].bar(labels, vals, color=["#1baf7a", "#eb6834", "#2a78d6", "#a3a29e"])
        for i, v in enumerate(vals):
            ax[1].text(i, v, str(v), ha="center", va="bottom")
        ax[1].set(title=f"Nodule fate at threshold {a.threshold} ({A} -> {B})", ylabel="nodules")
        for x in ax:
            x.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, name + ".png"), dpi=150)
        print(f"Figure: {os.path.join(a.out, name + '.png')}")
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {e})")


if __name__ == "__main__":
    main()
