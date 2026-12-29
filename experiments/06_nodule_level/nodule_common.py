"""Paths, data loading and shared statistics for the analyses A1-A4 (step 7) and A5 (step 5 v2).

All analyses use ONLY existing results (step-4 + v4 predictions), except A3 (inference on the internal validation)
and A5a (regenerating the noise to measure it).
"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.normpath(os.path.join(HERE, "..", "03_luna16_detection"))
sys.path.insert(0, P3)
from common import (ANN, PROJECT, CFG, CONFIG_NOISE, DET_CODE, MODELS, ORIG, RESAMPLED_V4, SIM_DIR, SPLIT,  # noqa: E402,F401
                   THRESHOLD, T, stable, uid_of)

sys.path.insert(0, DET_CODE)
import froc_luna16 as fr  # noqa: E402

STEP4 = f"{PROJECT}/results/step4"
STEP5 = f"{PROJECT}/results/step5"
STEP7 = f"{PROJECT}/results/step7"
A3_DIR = f"{STEP7}/a3_threshold_per_fold"
CONDS = ["original", "dose_50", "dose_25", "dose_10"]
FRAC = {"original": 1.0, "dose_50": 0.5, "dose_25": 0.25, "dose_10": 0.1}
# diameter groups aligned with the Lung-RADS solid-nodule cut-offs (6 / 8 / 15 mm); no categories assigned
SIZE_BINS = [(3.0, 4.0, "3-<4 mm"), (4.0, 6.0, "4-<6 mm"), (6.0, 8.0, "6-<8 mm"), (8.0, 15.0, "8-<15 mm"),
             (15.0, 1e9, ">=15 mm")]
NO_SCORE = 0.0  # nodule without any candidate within its radius (detector scores are >= 0.02)


def size_bin(d):
    for lo, hi, name in SIZE_BINS:
        if lo <= d < hi:
            return name
    return "<3 mm"


def load_scans():
    """The 888 scans with their test fold (from the step-4 selection)."""
    p = os.path.join(STEP4, "selections", "all_888.json")
    scans = json.load(open(p))["scans"]
    return [s["uid"] for s in scans], {s["uid"]: int(s["fold"]) for s in scans}


def load_annotations():
    ann = fr.read_rows(os.path.join(ANN, "annotations.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    exc = fr.read_rows(os.path.join(ANN, "annotations_excluded.csv"), ["coordX", "coordY", "coordZ", "diameter_mm"])
    return ann, exc


def load_candidates(cond):
    p = os.path.join(STEP4, cond, "detection", "result_all.csv")
    if not os.path.exists(p):
        sys.exit(f"missing {p} (step-4 results)")
    return fr.read_rows(p, ["coordX", "coordY", "coordZ", "probability"])


def per_scan_all(series, ann, exc, cands_by_cond):
    """per[cond][uid] = (tp_scores in annotation order, fp_scores), with the official LUNA16 rules."""
    return {c: {s: fr.per_scan_outcomes(ann.get(s, []), exc.get(s, []), cands_by_cond[c].get(s, []))
                for s in series} for c in cands_by_cond}


def best_score(v):
    return NO_SCORE if v <= fr.MISSED_SCORE / 2 else float(v)


def load_thresholds():
    """Thresholds: 'fix' = 0.4263 (chosen on test, historical) and, if A3 ran, 'per_fold' and 'internal_pooled'."""
    out = {"fix": {"type": "global", "value": THRESHOLD}}
    p = os.path.join(A3_DIR, "thresholds.json")
    if os.path.exists(p):
        j = json.load(open(p))
        out["per_fold"] = {"type": "fold", "value": {int(k): v for k, v in j["per_fold"].items()}}
        out["internal_pooled"] = {"type": "global", "value": j["internal_pooled"]}
    return out


def thr_for(thr, fold):
    return thr["value"][fold] if thr["type"] == "fold" else thr["value"]


def nodule_table(series, fold_of, ann, per):
    """One row per nodule: uid, index, fold, coordinates, diameter, maximum score within the radius per condition."""
    rows = []
    for s in series:
        for j, (x, y, z, d) in enumerate(ann.get(s, [])):
            r = {"seriesuid": s, "nodule": j, "fold": fold_of[s], "coordX": x, "coordY": y, "coordZ": z,
                 "diameter_mm": d, "size_bin": size_bin(d)}
            for c in per:
                r[f"score_{c}"] = best_score(per[c][s][0][j])
            rows.append(r)
    return rows


def fp_per_scan(per_c, series, thr, fold_of):
    n = 0
    for s in series:
        t = thr_for(thr, fold_of[s])
        n += sum(1 for v in per_c[s][1] if v >= t)
    return n / len(series)


def fast_cpm(tp_scores, fp_scores, n_scans):
    """CPM identical to fr.froc_from_scores + fr.sens_at (same thresholds, same interpolation), vectorised."""
    tp = np.asarray(tp_scores, float)
    fp = np.sort(np.asarray(fp_scores, float))
    if len(tp) == 0:
        return 0.0
    thr = np.unique(np.concatenate([tp[tp > fr.MISSED_SCORE], fp]))[::-1]
    tps = np.sort(tp)
    fps = np.concatenate([[0.0], (len(fp) - np.searchsorted(fp, thr, side="left")) / n_scans])
    sens = np.concatenate([[0.0], (len(tps) - np.searchsorted(tps, thr, side="left")) / len(tps)])
    order = np.argsort(fps, kind="stable")
    return float(np.mean([np.interp(t, fps[order], sens[order]) for t in fr.FP_TARGETS]))


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def cluster_boot_index(clusters, n_boot, seed=0):
    """Bootstrap over scans: weight vector (how many times each row appears)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield cnt[inv]


def pct(v, q):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) else float("nan")


def logistic(X, y, w=None, ridge=1e-6, iters=60):
    """Weighted logistic regression (IRLS). X includes the column of ones. Returns the coefficients."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
        W = w * p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - p)) - ridge * b)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def logistic_cluster_robust(X, y, clusters):
    """Logistic regression + cluster-robust standard errors (sandwich, as a GEE with working independence).
    Returns (b, se). Cluster = scan (nodules of the same scan are not independent)."""
    b = logistic(X, y)
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
    H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1])
    Hi = np.linalg.inv(H)
    U = X * (y - p)[:, None]
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    S = np.zeros((len(uniq), X.shape[1]))
    np.add.at(S, inv, U)
    G = len(uniq)
    meat = S.T @ S * (G / max(G - 1, 1))
    V = Hi @ meat @ Hi
    return b, np.sqrt(np.diag(V))


def write_csv(path, rows, fields=None):
    if not rows:
        open(path, "w").write("")
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in fields})


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
