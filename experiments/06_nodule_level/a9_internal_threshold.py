#!/usr/bin/env python3
"""A9: nodule-level results for ALL conditions at the independent threshold (intern_comun, A3) and at the historical
0.4263 (chosen on test, kept as a sensitivity analysis). No new inference.

For each pair A -> B: sensitivity and FP/scan at threshold, kept / lost / recovered / missed in both; plus the
reproducible core at 10 % (lost vs the original in both noise realizations: doza_10 and E1_sino_d10_s2).
Pairs with missing predictions are skipped. Check: at 0.4263 the counts must equal the compare_conditions.py files.
Outputs: <rezultate/pas7/a9>/a9_prag_intern.json.

  python a9_internal_threshold.py          # CPU, ~2-5 min
"""
import json
import os

import numpy as np

from nodule_common import ART, PAS4, PAS7, best_score, fr, load_annotations, load_scans, load_thresholds, thr_for

OUT = os.path.join(PAS7, "a9")
PAIRS = [("original", "doza_50"), ("original", "doza_25"), ("original", "doza_10"),
         ("original", "E1_sino_d10_s2"), ("doza_10", "E1_sino_d10_s2"),
         ("original", "E2_nps_d10"), ("original", "E2_alb_d10"), ("doza_10", "E2_nps_d10"), ("doza_10", "E2_alb_d10"),
         ("original", "E9_sino_40mAs"), ("original", "E9_sino_20mAs"),
         ("original", "D_redcnn_orig"), ("original", "D_bilat_orig"),
         ("doza_10", "D_redcnn_d10"), ("doza_10", "D_bilat_d10"),
         ("E9_sino_20mAs", "D_redcnn_20mAs"), ("E9_sino_20mAs", "D_bilat_20mAs"),
         ("doza_10", "E5_sino_d10_x092"), ("doza_10", "E5_sino_d10_x108"),
         ("doza_10", "E2L_nps_d10"), ("doza_10", "E2L_alb_d10"),
         ("E1_sino_d10_s2", "E2R_nps_d10_s2"), ("E1_sino_d10_s2", "E2R_alb_d10_s2"),
         ("doza_10", "E2V_nps_d10")]
CMP_DIRS = [os.path.join(ART, "rezultate", d) for d in ("pas4", "pas9", "pas6")]


def main():
    os.makedirs(OUT, exist_ok=True)
    series, fold_of = load_scans()
    ann, exc = load_annotations()
    thresholds = {k: v for k, v in load_thresholds().items() if k in ("intern_comun", "fix")}
    if "intern_comun" not in thresholds:
        print("WARNING: A3 missing (praguri.json): threshold 0.4263 only")
    conds = sorted({c for p in PAIRS for c in p})
    S, FPS = {}, {}
    for c in conds:
        p = os.path.join(PAS4, c, "detectie", "result_all.csv")
        if not os.path.exists(p):
            continue
        cand = fr.read_rows(p, ["coordX", "coordY", "coordZ", "probability"])
        S[c], FPS[c] = {}, {}
        for s in series:
            tp, fp = fr.per_scan_outcomes(ann.get(s, []), exc.get(s, []), cand.get(s, []))
            S[c][s] = [best_score(v) for v in tp]
            FPS[c][s] = np.asarray(fp, float)
    print(f"conditions found: {len(S)}/{len(conds)}")
    nod = [(s, j) for s in series for j in range(len(ann.get(s, [])))]

    def det(c, thr):
        return np.array([S[c][s][j] >= thr_for(thr, fold_of[s]) for s, j in nod])

    def fp_scan(c, thr):
        return float(sum(np.sum(FPS[c][s] >= thr_for(thr, fold_of[s])) for s in series) / len(series))

    R = {"praguri": {k: v["value"] for k, v in thresholds.items()}, "n_noduli": len(nod), "perechi": {}, "verificare": {}}
    for tname, thr in thresholds.items():
        for A, B in PAIRS:
            if A not in S or B not in S:
                continue
            a, b = det(A, thr), det(B, thr)
            R["perechi"].setdefault(f"{A} -> {B}", {})[tname] = {
                "sens_A": float(a.mean()), "sens_B": float(b.mean()), "fp_scan_A": fp_scan(A, thr), "fp_scan_B": fp_scan(B, thr),
                "pastrati": int((a & b).sum()), "pierduti": int((a & ~b).sum()), "recuperati": int((~a & b).sum()),
                "ratati_ambele": int((~a & ~b).sum())}
        if all(c in S for c in ("original", "doza_10", "E1_sino_d10_s2")):
            o, d1, d2 = det("original", thr), det("doza_10", thr), det("E1_sino_d10_s2", thr)
            R.setdefault("nucleu_reproductibil_10", {})[tname] = {
                "pierduti_realizarea_1": int((o & ~d1).sum()), "pierduti_realizarea_2": int((o & ~d2).sum()),
                "pierduti_in_ambele": int((o & ~d1 & ~d2).sum())}
    # check at 0.4263 against compare_conditions.py
    for A, B in PAIRS:
        key = f"{A} -> {B}"
        if key not in R["perechi"] or "fix" not in R["perechi"][key]:
            continue
        for d in CMP_DIRS:
            p = os.path.join(d, f"comparatie_{A}_vs_{B}.json")
            if os.path.exists(p):
                ref = json.load(open(p))["nodule_fate_at_threshold"]
                x = R["perechi"][key]["fix"]
                ok = (x["pastrati"], x["pierduti"], x["recuperati"]) == (ref["kept"], ref["lost"], ref["recovered"])
                R["verificare"][key] = {"fisier": p, "OK": ok}
                break
    json.dump(R, open(os.path.join(OUT, "a9_prag_intern.json"), "w"), indent=1)
    for key, v in R["perechi"].items():
        parts = []
        for tname in ("intern_comun", "fix"):
            if tname in v:
                x = v[tname]
                parts.append(f"{tname}: sens {x['sens_A']:.4f}->{x['sens_B']:.4f}, FP/scan {x['fp_scan_A']:.2f}->"
                             f"{x['fp_scan_B']:.2f}, {x['pastrati']}/{x['pierduti']}/{x['recuperati']}/{x['ratati_ambele']}")
        print(f"{key:36s} " + " | ".join(parts))
    for tname, v in R.get("nucleu_reproductibil_10", {}).items():
        print(f"reproducible core at 10 % ({tname}): {v}")
    print("\nCheck against compare_conditions.py (0.4263; kept/lost/recovered):")
    for k, v in R["verificare"].items():
        print(f"  {k}: {'OK' if v['OK'] else 'DIFFERENT'}")
    print(f"\nWritten: {OUT}/a9_prag_intern.json")


if __name__ == "__main__":
    main()
