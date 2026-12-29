#!/usr/bin/env python3
"""A2: sensitivity per subgroup at each dose, with 95 % CIs by PAIRED bootstrap over scans.

Subgroups: size (3-<4, 4-<6, 6-<8, 8-<15, >=15 mm; no Lung-RADS categories assigned); juxtapleural yes/no (A1);
manufacturer (GE / other), kernel (BONE / other), slice thickness (<=1 / 1.25-1.5 / >=2 mm); ABSOLUTE target dose
f x mAs >= 10 vs < 10 mAs (at 6-40 mAs, "10 %" means 0.6-4 mAs, outside the validated range).
Two measures, on the same scans and nodules at all doses:
  1. sensitivity at threshold (fixed 0.4263 and, if A3 ran, per_fold and internal_pooled = 0.4312, the main threshold),
     difference from the original + paired CI;
  2. "subgroup CPM" (approximation without a fixed threshold): the thresholds at which ALL scans have 1/8 ... 8
     FP/scan, then the fraction of subgroup nodules above each, mean over the 7 points (all FPs are used).
Bootstrap over scans (nodules of a scan stay together), 2000 replicates, same resamples for original and low dose.
No multiple-comparison correction: the analysis is EXPLORATORY.
Outputs in <results/step7/a2>: a2_subgroups.csv, a2_subgroups.json, a2_forest_<threshold>.png.

  python a2_subgroups.py            # after A1 (ideally after A3); ~10-20 min, CPU
"""
import argparse
import json
import os
import sys

import numpy as np

from nodule_common import (CONDS, FRAC, STEP5, STEP7, cluster_boot_index, load_annotations, load_candidates, load_scans,
                        load_thresholds, pct, per_scan_all, read_csv, thr_for, write_csv)

OUT = os.path.join(STEP7, "a2")
FP_TARGETS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def weighted_thresholds(fp_s, fp_scan, w_scan, order):
    """Thresholds at which the weighted FP sum / weighted number of scans = each target."""
    w = w_scan[fp_scan][order]
    cw = np.cumsum(w)
    nw = w_scan.sum()
    s_sorted = fp_s[order]
    out = []
    for t in FP_TARGETS:
        i = np.searchsorted(cw, t * nw, side="left")
        out.append(s_sorted[i] if i < len(s_sorted) else -np.inf)
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    a1 = os.path.join(STEP7, "a1", "nodules_all.csv")
    if not os.path.exists(a1):
        sys.exit(f"missing {a1}: run a1_lost_nodules.py first")
    rows = read_csv(a1)
    meta_p = os.path.join(STEP5, "metadata_dicom.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    if not meta:
        print(f"(no {meta_p}: the manufacturer/kernel/thickness/mAs subgroups are skipped)")

    series, fold_of = load_scans()
    sidx = {s: i for i, s in enumerate(series)}
    ann, exc = load_annotations()
    cands = {c: load_candidates(c) for c in CONDS}
    per = per_scan_all(series, ann, exc, cands)
    thrs = load_thresholds()
    thrs = {k: v for k, v in thrs.items() if k in ("fix", "per_fold", "internal_pooled")}  # internal_pooled = 0.4312, the main threshold (added 3 Dec 2026)

    N = len(rows)
    nod_scan = np.array([sidx[r["seriesuid"]] for r in rows])
    diam = np.array([float(r["diameter_mm"]) for r in rows])
    score = {c: np.array([float(r[f"score_{c}"]) for r in rows]) for c in CONDS}
    fold = np.array([int(r["fold"]) for r in rows])
    fp = {}
    for c in CONDS:
        s_, i_ = [], []
        for s in series:
            for v in per[c][s][1]:
                s_.append(v)
                i_.append(sidx[s])
        s_ = np.asarray(s_)
        fp[c] = (s_, np.asarray(i_), np.argsort(-s_, kind="stable"))

    def m(s, k, default=None):
        return (meta.get(s) or {}).get(k, default)

    man = np.array([str(m(r["seriesuid"], "manufacturer", "?")).split()[0].upper() for r in rows])
    kern = np.array([str(m(r["seriesuid"], "kernel", "?")).upper() for r in rows])
    thick = np.array([float(m(r["seriesuid"], "slice_thickness_mm", np.nan) or np.nan) for r in rows])
    mas = np.array([float(m(r["seriesuid"], "exposure_mas", np.nan) or np.nan) for r in rows])
    juxta = np.array([r.get("juxtapleural", "") for r in rows])

    groups = [("all", lambda c: np.ones(N, bool))]
    for lo, hi, name in [(3, 4, "3-<4 mm"), (4, 6, "4-<6 mm"), (6, 8, "6-<8 mm"), (8, 15, "8-<15 mm"), (15, 1e9, ">=15 mm")]:
        groups.append((f"size {name}", lambda c, lo=lo, hi=hi: (diam >= lo) & (diam < hi)))
    groups += [("size <6 mm", lambda c: diam < 6), ("size >=6 mm", lambda c: diam >= 6)]
    if (juxta != "").any():
        groups += [("juxtapleural", lambda c: juxta == "1"), ("non-juxtapleural", lambda c: juxta == "0")]
    if meta:
        groups += [("manufacturer GE", lambda c: man == "GE"), ("other manufacturer", lambda c: man != "GE"),
                   ("kernel BONE", lambda c: kern == "BONE"), ("other kernel", lambda c: kern != "BONE"),
                   ("slice <=1 mm", lambda c: thick <= 1.0),
                   ("slice 1.25-1.5 mm", lambda c: (thick > 1.0) & (thick <= 1.5)),
                   ("slice >=2 mm", lambda c: thick >= 2.0),
                   ("target dose >=10 mAs", lambda c: FRAC[c] * mas >= 10.0),
                   ("target dose <10 mAs", lambda c: FRAC[c] * mas < 10.0)]

    # per-nodule thresholds (fixed or per fold)
    thr_nod = {t: np.array([thr_for(v, f) for f in fold]) for t, v in thrs.items()}

    def point(c, w_scan):
        """For one condition: 'detected at threshold' per nodule + the 'above the FROC thresholds' matrix (N x 7)."""
        th = weighted_thresholds(*fp[c][:2], w_scan, fp[c][2])
        return {t: score[c] >= thr_nod[t] for t in thr_nod}, score[c][:, None] >= th[None, :]

    ones = np.ones(len(series))
    base = {c: point(c, ones) for c in CONDS}
    boots = []  # per replicate: (nodule weights, results per condition)
    for w_scan in cluster_boot_index(np.arange(len(series)), a.bootstrap, seed=1):
        boots.append((w_scan[nod_scan].astype(float), {c: point(c, w_scan.astype(float)) for c in CONDS}))

    def wmean(x, w):
        return float((x * w).sum() / w.sum()) if w.sum() > 0 else float("nan")

    out_rows, res = [], {}
    for gname, gf in groups:
        for c in CONDS[1:]:
            g = gf(c)  # for "target dose" the subgroup depends on the dose
            if g.sum() < 5:
                continue
            gw = g.astype(float)
            rec = {"subgroup": gname, "condition": c, "n_nodules": int(g.sum()),
                   "n_scans": int(len(np.unique(nod_scan[g])))}
            for t in thr_nod:
                h0, h1 = base["original"][0][t], base[c][0][t]
                s0, s1 = wmean(h0, gw), wmean(h1, gw)
                d = [wmean(b[c][0][t], wn * gw) - wmean(b["original"][0][t], wn * gw) for wn, b in boots]
                rec.update({f"sens_original_{t}": s0, f"sens_{t}": s1, f"delta_sens_{t}": s1 - s0,
                            f"delta_sens_{t}_ci_lo": pct(d, 2.5), f"delta_sens_{t}_ci_hi": pct(d, 97.5),
                            f"lost_{t}": int((h0 & ~h1 & g).sum()), f"recovered_{t}": int((~h0 & h1 & g).sum())})
            c0 = wmean(base["original"][1].mean(1), gw)
            c1 = wmean(base[c][1].mean(1), gw)
            dc = [wmean(b[c][1].mean(1), wn * gw) - wmean(b["original"][1].mean(1), wn * gw) for wn, b in boots]
            rec.update({"cpm_subgroup_original": c0, "cpm_subgroup": c1, "delta_cpm_subgroup": c1 - c0,
                        "delta_cpm_subgroup_ci_lo": pct(dc, 2.5), "delta_cpm_subgroup_ci_hi": pct(dc, 97.5)})
            out_rows.append(rec)
            res.setdefault(gname, {})[c] = rec
    write_csv(os.path.join(OUT, "a2_subgroups.csv"), out_rows)
    json.dump({"bootstrap": a.bootstrap, "thresholds": list(thr_nod), "results": res,
               "note": "exploratory, no correction for multiple comparisons; subgroup CPM = approximation"},
              open(os.path.join(OUT, "a2_subgroups.json"), "w"), indent=1)

    for t in thr_nod:
        print(f"\n[threshold {t}] sensitivity original -> dose, difference [paired 95% CI] | lost/recovered")
        for r in out_rows:
            print(f"  {r['subgroup']:22s} {r['condition']:8s} n={r['n_nodules']:4d}  {r[f'sens_original_{t}']:.3f} -> "
                  f"{r[f'sens_{t}']:.3f}  {r[f'delta_sens_{t}']:+.3f} [{r[f'delta_sens_{t}_ci_lo']:+.3f}; "
                  f"{r[f'delta_sens_{t}_ci_hi']:+.3f}]  {r[f'lost_{t}']}/{r[f'recovered_{t}']}")
    print("\nSubgroup CPM (no fixed threshold), 10 % dose:")
    for r in out_rows:
        if r["condition"] == "dose_10":
            print(f"  {r['subgroup']:22s} {r['cpm_subgroup_original']:.3f} -> {r['cpm_subgroup']:.3f} "
                  f"({r['delta_cpm_subgroup']:+.3f} [{r['delta_cpm_subgroup_ci_lo']:+.3f}; {r['delta_cpm_subgroup_ci_hi']:+.3f}])")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for t in thr_nod:
            sel = [r for r in out_rows if r["condition"] == "dose_10"]
            fig, ax = plt.subplots(figsize=(7, 0.32 * len(sel) + 1.2))
            y = np.arange(len(sel))[::-1]
            ax.errorbar([r[f"delta_sens_{t}"] for r in sel], y,
                        xerr=[[r[f"delta_sens_{t}"] - r[f"delta_sens_{t}_ci_lo"] for r in sel],
                              [r[f"delta_sens_{t}_ci_hi"] - r[f"delta_sens_{t}"] for r in sel]],
                        fmt="o", color="#2a78d6", capsize=3)
            ax.axvline(0, color="#a3a29e", lw=1)
            ax.set_yticks(y, [f"{r['subgroup']} (n={r['n_nodules']})" for r in sel], fontsize=8)
            ax.set(xlabel=f"sensitivity difference at 10 % (threshold {t}), paired 95 % CI")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"a2_forest_{t}.png"), dpi=150)
            plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {e})")
    print(f"\nWritten: {OUT}/a2_subgroups.csv, a2_subgroups.json, a2_forest_*.png")


if __name__ == "__main__":
    main()
