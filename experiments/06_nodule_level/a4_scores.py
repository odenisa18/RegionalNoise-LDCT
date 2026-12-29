#!/usr/bin/env python3
"""A4: change of each nodule's score with dose and probability of being lost as a function of the initial score.

  1. score delta (dose - original) per nodule: median and 95 % CI (bootstrap over scans), per size group;
  2. for nodules DETECTED on the original: P(lost) per bin of the margin to threshold
     (margin = logit(initial score) - logit(threshold)), at each dose;
  3. logistic regression with cluster-robust standard errors (scan = cluster, as a GEE):
        logit P(lost) = b0 + b1 * margin + b2 * log2(diameter) + b3 * juxtapleural, per dose -> OR per variable;
  4. figure: original score vs score at 10 %, with the threshold.
Without repeated noise realizations (E1) the dose effect cannot be separated from the normal score fluctuation
between realizations; these results describe the step-4 realization.
Outputs in <results/step7/a4>: a4_scores.json, a4_margin.csv, a4_score_original_vs_10.png.

  python a4_scores.py          # after A1 (ideally A3); ~1 min, CPU
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from nodule_common import (CONDS, STEP7, cluster_boot_index, load_thresholds, logistic_cluster_robust, pct, read_csv,
                        thr_for, wilson, write_csv)

OUT = os.path.join(STEP7, "a4")
MARGIN_BINS = [(-1e9, 0.5, "0-0,5"), (0.5, 1.0, "0,5-1"), (1.0, 2.0, "1-2"), (2.0, 3.0, "2-3"), (3.0, 1e9, ">=3")]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    p1 = os.path.join(STEP7, "a1", "nodules_all.csv")
    if not os.path.exists(p1):
        sys.exit(f"missing {p1}: run a1_lost_nodules.py first")
    rows = read_csv(p1)
    thrs = {k: v for k, v in load_thresholds().items() if k in ("fix", "per_fold")}
    scan = np.array([r["seriesuid"] for r in rows])
    diam = np.array([float(r["diameter_mm"]) for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    juxta = np.array([1.0 if r.get("juxtapleural") == "1" else 0.0 for r in rows])
    has_juxta = any(r.get("juxtapleural") in ("0", "1") for r in rows)
    sc = {c: np.array([float(r[f"score_{c}"]) for r in rows]) for c in CONDS}
    sbin = np.array([r["size_bin"] for r in rows])
    R = {"n_nodules": len(rows), "note": "a single noise realization per dose; without E1 the normal fluctuation cannot be separated"}

    # 1. score change
    R["delta_score"] = {}
    for c in CONDS[1:]:
        d = sc[c] - sc["original"]
        out = {}
        for name in ["all"] + sorted(set(sbin)):
            g = np.ones(len(d), bool) if name == "all" else sbin == name
            bs = []
            for w in cluster_boot_index(scan[g], a.bootstrap, seed=2):
                bs.append(float(np.median(np.repeat(d[g], w))))
            out[name] = {"n": int(g.sum()), "median": float(np.median(d[g])), "CI95": [pct(bs, 2.5), pct(bs, 97.5)],
                         "fraction_drops": float(np.mean(d[g] < 0)), "fraction_drops_above_0.1": float(np.mean(d[g] < -0.1))}
        R["delta_score"][c] = out

    # 2-3. P(lost) vs margin to threshold
    margin_rows = []
    R["loss_vs_margin"] = {}
    for t, thr in thrs.items():
        th = np.array([thr_for(thr, f) for f in fold])
        det0 = sc["original"] >= th
        marg = logit(sc["original"]) - logit(th)
        R["loss_vs_margin"][t] = {}
        for c in CONDS[1:]:
            lost = det0 & (sc[c] < th)
            tab = []
            for lo, hi, name in MARGIN_BINS:
                g = det0 & (marg >= lo) & (marg < hi)
                k, n = int(lost[g].sum()), int(g.sum())
                rec = {"threshold": t, "condition": c, "margin_logit": name, "n_detected": n, "lost": k,
                       "p_lost": k / n if n else float("nan"), "wilson_lo": wilson(k, n)[0], "wilson_hi": wilson(k, n)[1]}
                tab.append(rec)
                margin_rows.append(rec)
            X = [np.ones(det0.sum()), marg[det0], np.log2(diam[det0])]
            names = ["intercept", "margin_logit", "log2_diameter"]
            n_jl = int((lost & (juxta == 1)).sum())
            if has_juxta and n_jl >= 3 and int((lost & (juxta == 0)).sum()) >= 3:
                X.append(juxta[det0])
                names.append("juxtapleural")
            elif has_juxta:
                print(f"   ({t}, {c}: only {n_jl} lost juxtapleural nodules -> variable removed from the model, OR not estimable)")
            X = np.column_stack(X)
            y = lost[det0].astype(float)
            if y.sum() >= 5:
                b, se = logistic_cluster_robust(X, y, scan[det0])
                model = {n: {"OR": float(math.exp(bb)), "CI95": [float(math.exp(bb - 1.96 * s)), float(math.exp(bb + 1.96 * s))]}
                         for n, bb, s in zip(names, b, se) if n != "intercept"}
            else:
                model = {"note": f"too few lost nodules ({int(y.sum())}) for the model"}
            lost_m = marg[lost]
            R["loss_vs_margin"][t][c] = {
                "table": tab, "model_logistic_robust": model,
                "lost_total": int(lost.sum()),
                "lost_with_margin_below_1": int((lost_m < 1).sum()),
                "lost_with_score_initial_above_0.9": int((lost & (sc["original"] >= 0.9)).sum()),
                "score_initial_median_lost": float(np.median(sc["original"][lost])) if lost.any() else None,
                "score_initial_median_kept": float(np.median(sc["original"][det0 & ~lost]))}
    write_csv(os.path.join(OUT, "a4_margin.csv"), margin_rows)
    json.dump(R, open(os.path.join(OUT, "a4_scores.json"), "w"), indent=1)

    print("Score delta (dose - original), median [95% CI]:")
    for c in CONDS[1:]:
        x = R["delta_score"][c]
        print(f"  {c}: " + " | ".join(f"{k} {v['median']:+.3f} [{v['CI95'][0]:+.3f}; {v['CI95'][1]:+.3f}]"
                                       for k, v in x.items()))
    for t in thrs:
        print(f"\n[threshold {t}] P(lost) per logit margin to threshold (nodules detected on the original only):")
        for c in CONDS[1:]:
            x = R["loss_vs_margin"][t][c]
            print(f"  {c}: " + " | ".join(f"{r['margin_logit']}: {r['lost']}/{r['n_detected']}" for r in x["table"]))
            print(f"     lost {x['lost_total']}, of which with margin < 1: {x['lost_with_margin_below_1']}, "
                  f"with initial score >= 0.9: {x['lost_with_score_initial_above_0.9']}")
            mdl = x["model_logistic_robust"]
            if "note" not in mdl:
                print("     OR (95% CI, cluster-robust): " + ", ".join(
                    f"{k} {v['OR']:.2f} [{v['CI95'][0]:.2f}-{v['CI95'][1]:.2f}]" for k, v in mdl.items()))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.6, 5.2))
        small = diam < 6
        ax.scatter(sc["original"][~small], sc["dose_10"][~small], s=8, alpha=0.5, color="#2a78d6", label=">= 6 mm")
        ax.scatter(sc["original"][small], sc["dose_10"][small], s=8, alpha=0.6, color="#eb6834", label="< 6 mm")
        t0 = thrs["fix"]["value"]
        ax.axvline(t0, color="#a3a29e", lw=1, ls="--")
        ax.axhline(t0, color="#a3a29e", lw=1, ls="--")
        ax.plot([0, 1], [0, 1], color="#52514e", lw=0.8)
        ax.set(xlabel="score on original", ylabel="score at 10 %", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
               title="Score of each nodule (lines: threshold 0.4263)")
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "a4_score_original_vs_10.png"), dpi=150)
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {e})")
    print(f"\nWritten: {OUT}/a4_scores.json, a4_margin.csv, a4_score_original_vs_10.png")


if __name__ == "__main__":
    main()
