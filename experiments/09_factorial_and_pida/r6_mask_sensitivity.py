#!/usr/bin/env python3
"""R6: sensitivity of the Mayo regional-noise results to the region-mask definition.

No detector. GPU for noise generation (~8 min, as F6/F7), CPU for the mask variants (~1 min per patient); ~1 h.

Rule fixed on 28 Dec 2026, before running; variants added on 29 Dec 2026, still before running
(supervisor review, point 7.1: lung [-950,-650] and [-900,-600] HU, soft tissue [-150,100] HU, lung erosion 2 px,
two representative combinations; ranking of M1-M5 and PIDA; deviations from the baseline).

Only the evaluation masks change. Simulator, seeds, gains and the 40 test patients are those of R5 / E2P.2 / F6-F7
(gains are read from r5_summary.json and e2p2_summary.json; nothing is recalibrated). The simulator's internal
mask (I0 estimation) is part of generation and is not changed.

Baseline (compare_with_mayo.masks): full-dose image smoothed with a 2-px Gaussian; tissue -150..150 HU eroded 4 px;
lung -950..-600 HU eroded 3 px; slices with > 400 px in the region; noise = SD of the added-noise image,
median over valid slices (of 48). Variants change one parameter at a time, plus combinations (see VARIANTS).

Primary output: error of the lung/tissue noise ratio (RNR) vs Mayo; it does not depend on the gain.
Secondary: tissue and lung errors with the fixed R5 / E2P.2 gains (as in Table 4).
Descriptive rule: the Table 4 conclusion is stable if, in EVERY variant,
  C1  median RNR error >= +10 % for M1 and for M2;
  C2  |median RNR error| <= 10 % for M3, M4 and M5;
  C3  min(M1, M2) - max(M3, M4) >= 10 percentage points.
All failing variants are reported; no variant is chosen after the run. CIs: patient bootstrap, 2000 replicates.
Also reported (descriptive): ranking of M1-M5 and PIDA_global by |median error|, and deviations from the baseline.
Stop checks: (1) the baseline reproduces compare_with_mayo.masks exactly; (2) baseline tissue and lung errors match
r5_patients.csv / e2p2_patients.csv within 0.01 pp for every patient and model.
Output: results_mayo/r6_masks/{r6_summary.json, r6_patients.csv}

  python r6_mask_sensitivity.py --mayo $NOISE_STUDY_HOME/project/data/mayo_chest --limit 2  # test
  python r6_mask_sensitivity.py --mayo $NOISE_STUDY_HOME/project/data/mayo_chest
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.stats import kendalltau

from revision_common import CONFIG_NOISE, P2
from image_domain_models import MODELS, generate_m1_m4
import pida_dicaugment as P

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, P2)
from compare_with_mayo import DOSE_MAYO, load_patients, masks, merge_config, metrics, split_patients  # noqa: E402
from e3_calibrated_comparators import boot_median  # noqa: E402
from noise_simulator import NoiseSimulator, highpass, stable_seed  # noqa: E402

METHODS = ("M5",) + tuple(MODELS) + ("PIDA_original", "PIDA_global", "PIDA_lung")
ORDER = ("M1", "M2", "M3", "M4", "M5", "PIDA_global")   # models ranked in each variant
TOL = 0.01   # percentage points
THRESHOLD = 10.0  # % (rule C1-C3)

BASE = {"smooth": 2.0, "t_win": (-150.0, 150.0), "t_er": 4, "l_win": (-950.0, -600.0), "l_er": 3, "min_px": 400,
        "min_slices": 1, "body3d": False, "lung3d": False, "vessels_px": 0, "grad_q": None}
# (name, description, overrides); names and descriptions are kept in Romanian, as in the result files.
VARIANTS = [
    ("base", "definition from R5 / E2P.2", {}),
    ("smooth_1px", "Gaussian smoothing 1 px", {"smooth": 1.0}),
    ("smooth_3px", "Gaussian smoothing 3 px", {"smooth": 3.0}),
    ("tissue_-100_100", "tissue -100..100 HU", {"t_win": (-100.0, 100.0)}),
    ("tissue_-150_100", "tissue -150..100 HU", {"t_win": (-150.0, 100.0)}),
    ("tissue_-200_200", "tissue -200..200 HU", {"t_win": (-200.0, 200.0)}),
    ("tissue_0_100", "tissue 0..100 HU (no fat)", {"t_win": (0.0, 100.0)}),
    ("tissue_erosion_2", "tissue erosion 2 px", {"t_er": 2}),
    ("tissue_erosion_6", "tissue erosion 6 px", {"t_er": 6}),
    ("tissue_erosion_8", "tissue erosion 8 px", {"t_er": 8}),
    ("lung_-950_-650", "lung -950..-650 HU", {"l_win": (-950.0, -650.0)}),
    ("lung_-900_-600", "lung -900..-600 HU", {"l_win": (-900.0, -600.0)}),
    ("lung_-900_-700", "lung -900..-700 HU", {"l_win": (-900.0, -700.0)}),
    ("lung_-950_-500", "lung -950..-500 HU", {"l_win": (-950.0, -500.0)}),
    ("lung_erosion_1", "lung erosion 1 px", {"l_er": 1}),
    ("lung_erosion_2", "lung erosion 2 px", {"l_er": 2}),
    ("lung_erosion_5", "lung erosion 5 px", {"l_er": 5}),
    ("lung_erosion_8", "lung erosion 8 px", {"l_er": 8}),
    ("body_3D", "3-D body mask, eroded 6 px", {"body3d": True}),
    ("lung_3D", "3-D lung mask (connected components)", {"lung3d": True}),
    ("without_vessels_2px", "without the pixels within 2 px of > -600 HU", {"vessels_px": 2}),
    ("gradient_P75", "gradient <= percentile 75", {"grad_q": 75}),
    ("gradient_P50", "gradient <= percentile 50", {"grad_q": 50}),
    ("min_px_200", "at least 200 px per slice", {"min_px": 200}),
    ("min_px_1000", "at least 1000 px per slice", {"min_px": 1000}),
    ("min_px_2000", "at least 2000 px per slice", {"min_px": 2000}),
    ("min_slices_24", "at least 24 valid slices out of 48", {"min_slices": 24}),
    ("combined_A", "tissue -100..100 erosion 2 + lung -900..-600 erosion 2",
     {"t_win": (-100.0, 100.0), "t_er": 2, "l_win": (-900.0, -600.0), "l_er": 2}),
    ("combined_B", "tissue -150..100 erosion 6 + lung -950..-650 erosion 5",
     {"t_win": (-150.0, 100.0), "t_er": 6, "l_win": (-950.0, -650.0), "l_er": 5}),
    ("strict", "3-D body + 3-D lung + no vessels + gradient P75 + erosion 6/5 + 1000 px + 24 slices",
     {"body3d": True, "lung3d": True, "vessels_px": 2, "grad_q": 75, "t_er": 6, "l_er": 5, "min_px": 1000,
      "min_slices": 24}),
]
KEYS = ("sigma_err_pct", "sigma_lung_err_pct", "rnr_err_pct")


# ------------------------------------------------------------------------------------------------ generation
def generate(p, sim, gain, g_pida, kernels):
    """Same generation as f6_f7_mayo_figures.py (= R5 and E2P.2): same seeds, same gains."""
    img, calib = p.ours(sim, DOSE_MAYO, stable_seed(p.pid, "validation"))
    D = {"M5": img - p.full}
    raw, _ = generate_m1_m4(sim, p.full, DOSE_MAYO, p.sinos, calib["I0"], p.sp[0], p.sp[1],
                             stable_seed(p.pid, "factorial"))
    for m in MODELS:
        D[m] = gain[m] * (sim._finish(p.full, raw[m]) - p.full)
    mo = lambda X: metrics(X, p.mk, p.sp[0], p.sp[1], corners=p.corners)  # noqa: E731
    m5 = mo(D["M5"])
    kname, _ = P.map_kernel(p.tags.get("kernel"))
    H, W = p.full.shape[1:]
    field = P.unit_field_2d(kernels, kname, (H, W), p.sp[0], p.sp[1], stable_seed(p.pid, "PIDA"))
    mu = mo(P.add_pida_zhw(np.zeros_like(p.full), field, 1000.0) / 1000.0)
    rs = np.random.RandomState(stable_seed(p.pid, "PIDA_mag") & 0xFFFFFFFF)
    mags = {"PIDA_original": float(rs.uniform(50, 150)), "PIDA_global": m5["sigma_tissue"] / mu["sigma_tissue"],
            "PIDA_lung": m5["sigma_lung"] / mu["sigma_lung"]}
    for v, mg in mags.items():
        D[v] = P.add_pida_zhw(p.full, field, mg) - p.full
    D["PIDA_global"] = g_pida * D["PIDA_global"]
    p.sinos = None
    return D


# ------------------------------------------------------------------------------------------------ masks
def smooth(full, s):
    """As compare_with_mayo.masks: image minus its high-pass part (Gaussian, s px), in blocks of 16 slices."""
    t = torch.from_numpy(np.ascontiguousarray(full))
    return torch.cat([t[i: i + 16] - highpass(t[i: i + 16], s) for i in range(0, t.shape[0], 16)]).numpy()


def erode(m, r):
    """Square erosion (2r+1), identical to noise_simulator.tissue_mask (max-pool on the complement)."""
    if r <= 0:
        return m
    x = torch.from_numpy(m.astype(np.float32)).unsqueeze(1)
    return (1.0 - F.max_pool2d(1.0 - x, 2 * r + 1, stride=1, padding=r)).squeeze(1).numpy() > 0.5


def dilate(m, r):
    x = torch.from_numpy(m.astype(np.float32)).unsqueeze(1)
    return F.max_pool2d(x, 2 * r + 1, stride=1, padding=r).squeeze(1).numpy() > 0.5


def window(s, w):
    return (s >= w[0]) & (s <= w[1])


def body_filled(s):
    """Largest 3-D connected component of > -500 HU, holes (lungs) filled per slice."""
    lab, n = ndimage.label(s > -500.0)
    if n == 0:
        return np.zeros(s.shape, bool)
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    big = lab == int(sz.argmax())
    return np.stack([ndimage.binary_fill_holes(b) for b in big])


class Masks:
    """Masks of one patient for all variants; smoothing, body mask and gradient are computed once."""

    def __init__(self, full):
        self.full, self._s, self._body, self._g = full, {}, {}, {}

    def s(self, k):
        if k not in self._s:
            self._s[k] = smooth(self.full, k)
        return self._s[k]

    def body(self, k):
        if k not in self._body:
            self._body[k] = body_filled(self.s(k))
        return self._body[k]

    def grad(self, k):
        if k not in self._g:
            gy, gx = np.gradient(self.s(k), axis=(1, 2))
            self._g[k] = np.hypot(gx, gy)
        return self._g[k]

    def regions(self, v):
        s = self.s(v["smooth"])
        tissue = erode(window(s, v["t_win"]), v["t_er"])
        if v["lung3d"]:
            cand = window(s, v["l_win"]) & self.body(v["smooth"])
            lab, n = ndimage.label(cand)
            if n:
                sz = np.bincount(lab.ravel())
                sz[0] = 0
                keep = sz >= 0.1 * sz.max()
                keep[0] = False
                cand = keep[lab]
            lung = erode(cand, v["l_er"])
        else:
            lung = erode(window(s, v["l_win"]), v["l_er"])
        if v["body3d"]:
            core = erode(self.body(v["smooth"]), 6)
            tissue, lung = tissue & core, lung & core
        if v["vessels_px"]:
            lung = lung & ~dilate(self.full > -600.0, v["vessels_px"])
        if v["grad_q"] is not None:
            g = self.grad(v["smooth"])
            for R in (tissue, lung):
                for z in range(R.shape[0]):
                    if R[z].any():
                        R[z] &= g[z] <= np.percentile(g[z][R[z]], v["grad_q"])
        return tissue, lung


def sigma(D, R, min_px, min_slices):
    """As compare_with_mayo.metrics: median over valid slices of the SD inside the region."""
    v = [D[z][R[z]].std() for z in range(D.shape[0]) if R[z].sum() > min_px]
    return (float(np.median(v)) if len(v) >= max(1, min_slices) else float("nan")), len(v)


def read_csv(path):
    with open(path) as fh:
        return {r["patient"]: r for r in csv.DictReader(fh)}


def order(V, k):
    """Models of ORDER sorted by |median error| for metric k (best first)."""
    return sorted(ORDER, key=lambda m: abs(V["methods"][m][k]["median"]))


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", required=True)
    ap.add_argument("--config", default=CONFIG_NOISE)
    ap.add_argument("--kernels", default=os.path.join(HERE, "..", "..", "noise_models", "dicaugment_kernels"))
    ap.add_argument("--results", default=os.path.join(P2, "results_mayo"))
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(a.results, "r6_masks")
    os.makedirs(out, exist_ok=True)
    r5 = json.load(open(os.path.join(a.results, "r5_m1_m4", "r5_summary.json")))
    e2 = json.load(open(os.path.join(a.results, "e2p2_pida", "e2p2_summary.json")))
    gain, g_pida = r5["gain_tissue"], e2["gain_PIDA_global"]
    csv_r5 = read_csv(os.path.join(a.results, "r5_m1_m4", "r5_patients.csv"))
    csv_e2 = read_csv(os.path.join(a.results, "e2p2_pida", "e2p2_patients.csv"))
    print(f"gains read: M1-M4 {gain}, PIDA_global {g_pida:.4f}; {len(VARIANTS)} variants", flush=True)

    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    _, _, valid_ids = split_patients(a.mayo)
    if a.limit:
        valid_ids = valid_ids[: a.limit]
    t0 = time.time()
    rows, maxdif = [], 0.0
    for i, p in enumerate(load_patients(a, valid_ids), 1):
        D = generate(p, sim, gain, g_pida, a.kernels)
        mk = Masks(p.full)
        for name, _, over in VARIANTS:
            v = {**BASE, **over}
            tissue, lung = mk.regions(v)
            if name == "base":
                ref_t, ref_l, _, _ = masks(p.full)
                if not (np.array_equal(tissue, ref_t) and np.array_equal(lung, ref_l)):
                    sys.exit(f"STOP: {p.pid}: baseline variant does not reproduce compare_with_mayo.masks")
            st_m, nt = sigma(p.D_mayo, tissue, v["min_px"], v["min_slices"])
            sl_m, nl = sigma(p.D_mayo, lung, v["min_px"], v["min_slices"])
            rnr_m = sl_m / st_m
            row = {"patient": p.pid, "variant": name, "n_slices_tissue": nt, "n_slices_lung": nl,
                   "px_tissue_med": float(np.median(tissue.sum(axis=(1, 2)))),
                   "px_lung_med": float(np.median(lung.sum(axis=(1, 2)))), "rnr_mayo": rnr_m}
            for m in METHODS:
                st, _ = sigma(D[m], tissue, v["min_px"], v["min_slices"])
                sl, _ = sigma(D[m], lung, v["min_px"], v["min_slices"])
                row[f"{m}.sigma_err_pct"] = 100.0 * (st / st_m - 1.0)
                row[f"{m}.sigma_lung_err_pct"] = 100.0 * (sl / sl_m - 1.0)
                row[f"{m}.rnr_err_pct"] = 100.0 * ((sl / st) / rnr_m - 1.0)
                if name == "base":
                    src = csv_r5 if m in ("M5",) + tuple(MODELS) else csv_e2
                    for k in ("sigma_err_pct", "sigma_lung_err_pct"):
                        diff = row[f"{m}.{k}"] - float(src[p.pid][f"{m}.{k}"])
                        maxdif = max(maxdif, abs(diff))
                        if abs(diff) > TOL:
                            sys.exit(f"STOP: {p.pid} {m} {k}: {row[f'{m}.{k}']:.4f} here vs "
                                     f"{float(src[p.pid][f'{m}.{k}']):.4f} in table; generation differs from R5/E2P.2")
            rows.append(row)
        del D, mk
        b = next(r for r in rows if r["patient"] == p.pid and r["variant"] == "base")
        print(f"  [{i}/{len(valid_ids)}] {p.pid}: check OK | Mayo RNR {b['rnr_mayo']:.3f} | "
              f"RNR error M1 {b['M1.rnr_err_pct']:+.1f} %, M4 {b['M4.rnr_err_pct']:+.1f} % | "
              f"{time.time() - t0:.0f} s", flush=True)

    with open(os.path.join(out, "r6_patients.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    S = {"rule_date": "28 Dec 2026, variants added 29 Dec 2026 (before the run)",
         "n_patients": len(valid_ids), "base": {k: list(x) if isinstance(x, tuple) else x for k, x in BASE.items()},
         "gains": {**gain, "PIDA_global": g_pida}, "check_base_max_diff_pp": maxdif,
         "rule": {"C1": "median RNR error >= +10 % for M1 and M2",
                    "C2": "|median RNR error| <= 10 % for M3, M4, M5",
                    "C3": "min(M1,M2) - max(M3,M4) >= 10 pp"}, "variants": {}}
    half = a.nz // 2
    for name, descr, over in VARIANTS:
        R = [r for r in rows if r["variant"] == name]
        V = {"description": descr, "parameters": {k: list(x) if isinstance(x, tuple) else x for k, x in over.items()},
             "n_patients_valid": int(sum(np.isfinite(r["rnr_mayo"]) for r in R)),
             # unstable estimate: fewer than half of the slices valid in one of the two regions
             "n_patients_unstable": int(sum(min(r["n_slices_tissue"], r["n_slices_lung"]) < half for r in R)),
             "rnr_mayo_median": float(np.nanmedian([r["rnr_mayo"] for r in R])),
             "px_tissue_med": float(np.median([r["px_tissue_med"] for r in R])),
             "px_lung_med": float(np.median([r["px_lung_med"] for r in R])),
             "slices_tissue_med": float(np.median([r["n_slices_tissue"] for r in R])),
             "slices_lung_med": float(np.median([r["n_slices_lung"] for r in R])), "methods": {}}
        for m in METHODS:
            V["methods"][m] = {k: {"median": float(np.nanmedian([r[f"{m}.{k}"] for r in R])),
                                  "CI95": boot_median([r[f"{m}.{k}"] for r in R])} for k in KEYS}
        med = {m: V["methods"][m]["rnr_err_pct"]["median"] for m in METHODS}
        V["C1"] = bool(med["M1"] >= THRESHOLD and med["M2"] >= THRESHOLD)
        V["C2"] = bool(all(abs(med[m]) <= THRESHOLD for m in ("M3", "M4", "M5")))
        V["C3"] = bool(min(med["M1"], med["M2"]) - max(med["M3"], med["M4"]) >= THRESHOLD)
        S["variants"][name] = V
    B = S["variants"]["base"]
    for name, V in S["variants"].items():
        V["delta_vs_base_pp"] = {m: {k: V["methods"][m][k]["median"] - B["methods"][m][k]["median"]
                                          for k in KEYS} for m in METHODS}
        for k, tag in (("rnr_err_pct", "rnr"), ("sigma_lung_err_pct", "lung")):
            o, ob = order(V, k), order(B, k)
            V[f"order_{tag}"] = o
            V[f"same_order_{tag}_like_base"] = o == ob
            V[f"kendall_tau_{tag}"] = float(kendalltau([ob.index(m) for m in ORDER],
                                                       [o.index(m) for m in ORDER])[0])
    S["stable_all_variants"] = bool(all(V["C1"] and V["C2"] and V["C3"] for V in S["variants"].values()))
    S["variants_that_fail"] = [n for n, V in S["variants"].items() if not (V["C1"] and V["C2"] and V["C3"])]
    S["variants_with_other_order_rnr"] = [n for n, V in S["variants"].items() if not V["same_order_rnr_like_base"]]
    S["interval_per_variants"] = {m: {k: [min(V["methods"][m][k]["median"] for V in S["variants"].values()),
                                         max(V["methods"][m][k]["median"] for V in S["variants"].values())]
                                     for k in KEYS} for m in METHODS}
    json.dump(S, open(os.path.join(out, "r6_summary.json"), "w"), indent=1)

    print(f"\nBaseline check: max difference {maxdif:.4f} pp (limit {TOL}). Median RNR error (%):")
    print(f"  {'variant':18s} {'n':>3s} {'uns':>3s} " + " ".join(f"{m[:9]:>9s}" for m in METHODS)
          + "  C1  C2  C3  rank")
    for name, V in S["variants"].items():
        print(f"  {name:18s} {V['n_patients_valid']:3d} {V['n_patients_unstable']:3d} " +
              " ".join(f"{V['methods'][m]['rnr_err_pct']['median']:+9.1f}" for m in METHODS) + "  " +
              "  ".join("yes" if V[c] else " NO" for c in ("C1", "C2", "C3")) +
              ("  same" if V["same_order_rnr_like_base"] else "  DIFF"))
    print(f"\nStable in all variants: {'YES' if S['stable_all_variants'] else 'NO'}"
          + (f" (failing: {', '.join(S['variants_that_fail'])})" if S["variants_that_fail"] else ""))
    print(f"DONE in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
