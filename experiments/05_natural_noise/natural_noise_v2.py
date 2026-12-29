#!/usr/bin/env python3
"""A5: observational analysis of the natural noise, v2 (fixes the problems found in v1 on 25 Nov 2026).

  1. the SIMULATED model no longer mixes the natural between-scan variation: the noise effect is estimated WITHIN the
     same scan (all 4 conditions, with log2(natural noise of the scan) as covariate), so b1 comes only from our noise;
  2. the noise of the simulated scans is the MEASURED one (A5a: noise_simulated_measured.json), not the nominal
     sigma/sqrt(f); without A5a the nominal is used and the result is marked provisional;
  3. natural vs simulated is compared on the DIFFERENCE log(OR_sim) - log(OR_nat), with a CI from a COMMON bootstrap
     over scans (same resamples for both), not by overlapping two intervals;
  4. all CIs account for the correlation of nodules within a scan (bootstrap over scans);
  5. the natural model is reported and adjusted for manufacturer (GE), kernel (BONE) and slice thickness;
  6. besides "detected at threshold" (fixed 0.4263 and per fold from A3), a THRESHOLD-FREE outcome:
     logit(score) ~ same variables (linear regression).
Interpretation: observational association (patient, kernel, scanner can confound); no power for equivalence.
Writes <results/step5>/dose_natural_v2.json and dose_natural_v2.png.

  python natural_noise_v2.py          # after A1 (step 7) and A5a; a few minutes, CPU
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P7 = os.path.normpath(os.path.join(HERE, "..", "06_nodule_level"))
sys.path.insert(0, P7)
from nodule_common import (CONDS, FRAC, STEP4, STEP5, STEP7, cluster_boot_index, load_thresholds, logistic, pct,  # noqa: E402
                        read_csv, thr_for)


def ols(X, y, w):
    W = np.sqrt(w)[:, None]
    return np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    p1 = os.path.join(STEP7, "a1", "nodules_all.csv")
    if not os.path.exists(p1):
        sys.exit(f"missing {p1}: run a1_lost_nodules.py first (step 7)")
    rows = read_csv(p1)
    info = json.load(open(os.path.join(STEP4, "simulation_info.json")))
    meta_p = os.path.join(STEP5, "metadata_dicom.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    mz_p = os.path.join(STEP5, "noise_simulated_measured.json")
    mz = json.load(open(mz_p))["scans"] if os.path.exists(mz_p) else {}
    source = "measured (A5a)" if mz else "NOMINAL sigma/sqrt(f) - PROVISIONAL, run a5a_measure_simulated_noise.py"
    print(f"noise of the simulated scans: {source}")

    keep = [r for r in rows if np.isfinite(info.get(r["seriesuid"], {}).get("sigma_measured_median_hu", np.nan))]
    uids = np.array([r["seriesuid"] for r in keep])
    sig_nat = np.array([info[u]["sigma_measured_median_hu"] for u in uids])
    diam = np.array([float(r["diameter_mm"]) for r in keep])
    fold = np.array([int(r["fold"]) for r in keep])
    score = {c: np.array([float(r[f"score_{c}"]) for r in keep]) for c in CONDS}

    def sig_cond(c):
        if c == "original":
            return sig_nat
        f = FRAC[c]
        if mz:
            return np.array([mz.get(u, {}).get(f"sigma_d{f:g}", np.nan) for u in uids])
        return sig_nat / math.sqrt(f)

    sig = {c: sig_cond(c) for c in CONDS}
    ok = np.all([np.isfinite(sig[c]) for c in CONDS], axis=0)
    if (~ok).any():
        print(f"(skipping {int((~ok).sum())} nodules without measured noise for all doses)")
    m = lambda u, k: (meta.get(u) or {}).get(k)  # noqa: E731
    ge = np.array([1.0 if str(m(u, "manufacturer") or "").upper().startswith("GE") else 0.0 for u in uids])
    bone = np.array([1.0 if str(m(u, "kernel") or "").upper() == "BONE" else 0.0 for u in uids])
    thick = np.array([float(m(u, "slice_thickness_mm") or np.nan) for u in uids])
    has_meta = bool(meta) and np.isfinite(thick[ok]).all()

    thrs = {k: v for k, v in load_thresholds().items() if k in ("fix", "per_fold")}
    thr_nod = {t: np.array([thr_for(v, f) for f in fold]) for t, v in thrs.items()}

    # design matrices; rows = (nodule, condition); nod = nodule index (for the bootstrap over scans)
    idx = np.where(ok)[0]
    l2d, l2nat = np.log2(diam), np.log2(sig_nat)
    nat_X = {"unadjusted": np.column_stack([np.ones(len(idx)), l2nat[idx], l2d[idx]])}
    if has_meta:
        nat_X["adjusted"] = np.column_stack([np.ones(len(idx)), l2nat[idx], l2d[idx], ge[idx], bone[idx],
                                            np.log2(thick[idx])])
    sim_rows = np.concatenate([idx for _ in CONDS])
    sim_cond = np.concatenate([[c] * len(idx) for c in CONDS])
    sim_X = np.column_stack([np.ones(len(sim_rows)), np.concatenate([np.log2(sig[c][idx]) for c in CONDS]),
                             l2d[sim_rows], l2nat[sim_rows]])
    sim_score = np.concatenate([score[c][idx] for c in CONDS])
    nat_score = score["original"][idx]

    def logit_s(s):
        s = np.clip(s, 0.01, 0.99)
        return np.log(s / (1 - s))

    outcomes = {f"detected_threshold_{t}": (lambda t=t: ((nat_score >= thr_nod[t][idx]).astype(float),
                                                     (sim_score >= thr_nod[t][sim_rows]).astype(float)))
                for t in thr_nod}
    outcomes["logit_score_without_threshold"] = lambda: (logit_s(nat_score), logit_s(sim_score))

    def fit(kind, X, y, w):
        if kind == "logit":
            return logistic(X, y, w=w)[1]
        return ols(X, y, w)[1]

    R = {"source_noise_simulated": source, "n_nodules": int(len(idx)), "n_scans": int(len(np.unique(uids[idx]))),
         "bootstrap": a.bootstrap, "models": {}}
    scan_idx = uids[idx]
    for oname, of in outcomes.items():
        y_nat, y_sim = of()
        kind = "linear" if oname.startswith("logit_score") else "logit"
        res = {}
        est = {k: fit(kind, X, y_nat, np.ones(len(y_nat))) for k, X in nat_X.items()}
        est["simulated_in_scan"] = fit(kind, sim_X, y_sim, np.ones(len(y_sim)))
        boots = {k: [] for k in est}
        for w in cluster_boot_index(scan_idx, a.bootstrap, seed=3):
            w = w.astype(float)
            ws = np.concatenate([w for _ in CONDS])
            for k, X in nat_X.items():
                boots[k].append(fit(kind, X, y_nat, w))
            boots["simulated_in_scan"].append(fit(kind, sim_X, y_sim, ws))
        tr = (lambda b: float(math.exp(b))) if kind == "logit" else (lambda b: float(b))
        lab = "OR_at_doubling_noise" if kind == "logit" else "change_logit_score_at_doubling_noise"
        for k in est:
            bb = np.asarray(boots[k])
            res[k] = {lab: tr(est[k]), "CI95": [tr(pct(bb, 2.5)), tr(pct(bb, 97.5))]}
        for k in nat_X:
            d = np.asarray(boots["simulated_in_scan"]) - np.asarray(boots[k])
            de = est["simulated_in_scan"] - est[k]
            res[f"difference_simulated_minus_natural_{k}"] = {
                ("ratio_OR" if kind == "logit" else "difference"): tr(de),
                "CI95_bootstrap_pooled": [tr(pct(d, 2.5)), tr(pct(d, 97.5))]}
        R["models"][oname] = res

    # sensitivity per noise bin, natural vs simulated, with CI over scans (for the figure)
    edges = np.quantile(np.log2(sig_nat[idx]), np.linspace(0, 1, 6))
    allz = np.concatenate([np.log2(sig[c][idx]) for c in CONDS])
    edges = np.unique(np.concatenate([edges, [allz.max() + 1e-9]]))
    t0 = "fix"
    bins = []
    for small in (True, False):
        for src in ("natural", "simulated"):
            if src == "natural":
                z, hit, sc_, nodes = np.log2(sig_nat[idx]), nat_score >= thr_nod[t0][idx], scan_idx, idx
            else:
                low = sim_cond != "original"
                z = np.log2(np.concatenate([sig[c][idx] for c in CONDS]))[low]
                hit = (sim_score >= thr_nod[t0][sim_rows])[low]
                sc_, nodes = uids[sim_rows][low], sim_rows[low]
            dm = (diam[nodes] < 6) if small else (diam[nodes] >= 6)
            for b in range(len(edges) - 1):
                g = dm & (z >= edges[b]) & (z < edges[b + 1])
                if g.sum() < 15:
                    continue
                bs = [float((hit[g] * w).sum() / max(w.sum(), 1)) for w in cluster_boot_index(sc_[g], 500, seed=4)]
                bins.append({"nodules": "<6 mm" if small else ">=6 mm", "source": src, "noise_hu": float(2 ** np.median(z[g])),
                             "n": int(g.sum()), "sens": float(hit[g].mean()), "CI95": [pct(bs, 2.5), pct(bs, 97.5)]})
    R["sensitivity_per_intervals_noise_threshold_fix"] = bins
    R["interpretation"] = ("observational association; a simulated-natural difference whose CI contains 1 (OR ratio) does not "
                         "prove equivalence, it only shows that the data cannot tell them apart")
    json.dump(R, open(os.path.join(STEP5, "dose_natural_v2.json"), "w"), indent=1)

    print(f"\n{R['n_nodules']} nodules on {R['n_scans']} scans | simulated noise: {source}")
    for oname, res in R["models"].items():
        print(f"[{oname}]")
        for k, v in res.items():
            key = [x for x in v if x != "CI95" and not x.startswith("CI95")][0]
            ci = v.get("CI95", v.get("CI95_bootstrap_pooled"))
            print(f"  {k:42s} {key} {v[key]:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        for nod, mk in (("<6 mm", "o"), (">=6 mm", "s")):
            for src, col in (("natural", "#52514e"), ("simulated", "#2a78d6")):
                b = [x for x in bins if x["nodules"] == nod and x["source"] == src]
                if b:
                    ax.errorbar([x["noise_hu"] for x in b], [x["sens"] for x in b],
                                yerr=[[x["sens"] - x["CI95"][0] for x in b], [x["CI95"][1] - x["sens"] for x in b]],
                                marker=mk, color=col, ls="-" if src == "simulated" else ":", capsize=3,
                                label=f"{src}, nodules {nod}")
        ax.set(xscale="log", xlabel="measured noise (HU)", ylabel="sensitivity at threshold 0.4263",
               title="Natural vs simulated noise (CI over scans)")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(STEP5, "dose_natural_v2.png"), dpi=150)
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {e})")
    print(f"\nWritten: {STEP5}/dose_natural_v2.json, dose_natural_v2.png")


if __name__ == "__main__":
    main()
