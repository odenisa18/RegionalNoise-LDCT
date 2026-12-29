#!/usr/bin/env python3
"""R9: the -1024 HU floor on the Mayo validation, before and after, for M1-M5 and PIDA. GPU, ~1-1.5 h.

Added 29 Dec 2026 in answer to a review (point 2: state for every number whether it is before or after clipping, give
both values, and check the clipping of the Mayo images). Descriptive; no decision rule. Nothing of R5 / E2P.2 is
changed: same 10 calibration and 40 test patients, same 48 central slices, seeds, masks and estimator (ordinary SD of
the added noise per slice, median over slices).

1. Floor of the Mayo images (full dose and 10 %), per patient, on the 48 slices used by the metrics: minimum value;
   share of voxels at the floor (<= -1023.5 HU) in the lung, soft-tissue and body masks; share of lung voxels where the
   Mayo noise (10 % - full dose) is 0 because both images are at the floor.
2. Added noise of each model, in variants (k = M1..M4, v = PIDA_original / PIDA_global / PIDA_lung):
     M5_floor        our simulator, floor at -1024 HU (= R5 / E2P.2)
     M5_nofloor      the same realization without the floor
     k_R5            gain x (floored image - full dose): the order of R5, where the gain multiplies the clipped residual
     k_nofloor       gain' x noise, without the floor
     k_gain_floor    floor(full dose + gain' x noise) - full dose: the floor after the gain (the order used on LUNA16)
     v_nofloor       the E2P.2 variants (PIDA adds its field without a floor)
     v_floor         floor(full dose + PIDA noise) - full dose
   gain' = one tissue gain per model, fitted on the 10 calibration patients with the R5 rule (median of Mayo / model
   tissue SD), on the noise without the floor; it is used for both new variants (the floor does not reach soft tissue;
   the tissue error of both is reported). The gains of R5 and E2P.2 are read from their summaries and recomputed here
   as a check. Per variant: tissue and lung noise error vs Mayo, RNR and its error, ordinary SD in lung and tissue,
   share of lung voxels at or below the floor (lung_at_floor; without the floor these are below -1024 HU), minimum
   value in the body. The Mayo reference is clipped by the scanner, so it has no counterpart without the floor.
   floor_effect_paired: per patient, the variant with the floor minus the same variant without it (median, CI).
Stop checks: (1) the recomputed gains of k_R5 and PIDA_global match r5_summary.json / e2p2_summary.json within 0.1 %
(skipped with --limit); (2) for every test patient, the tissue and lung errors of M5_floor, k_R5 and v_nofloor match
r5_patients.csv / e2p2_patients.csv within 0.01 pp; (3) M5_nofloor equals M5_floor on every voxel above the floor.
Output: results_mayo/r9_floor/{r9_summary.json, r9_patients.csv}

  python r9_mayo_floor.py --mayo $NOISE_STUDY_HOME/project/data/mayo_chest [--limit 2]
"""
import argparse
import csv
import json
import os
import sys
import time
from contextlib import contextmanager

import numpy as np

from revision_common import CONFIG_NOISE, P2
from image_domain_models import MODELS, generate_m1_m4
import pida_dicaugment as P

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, P2)
from compare_with_mayo import DOSE_MAYO, compare, load_patients, merge_config, metrics, split_patients  # noqa: E402
from e3_calibrated_comparators import boot_median  # noqa: E402
from noise_simulator import NoiseSimulator, stable_seed  # noqa: E402

FLOOR = -1023.5      # HU; a voxel at or below this value is at the -1024 HU floor
TOL_PP = 0.01        # percentage points (check 2)
TOL_GAIN = 1e-3      # relative (check 1)
TOL_HU = 0.01        # HU (check 3)
PIDA_V = ("PIDA_original", "PIDA_global", "PIDA_lung")
VARIANTS = (["M5_floor", "M5_nofloor"] + [f"{m}_{s}" for m in MODELS for s in ("R5", "nofloor", "gain_floor")]
            + [f"{v}_{s}" for v in PIDA_V for s in ("nofloor", "floor")])
KEYS = ("sigma_err_pct", "sigma_lung_err_pct", "rnr", "rnr_err_pct", "sd_tissue_hu", "sd_lung_hu", "lung_at_floor",
        "min_body_hu")
MAYO_KEYS = ("full_min_hu", "low_min_hu", "low_min_body_hu", "lung_at_floor_full", "lung_at_floor_low",
             "tissue_at_floor_low", "body_at_floor_low", "lung_noise_erased", "sd_lung_hu", "sd_tissue_hu", "rnr")
# pairs (after, before) for the paired effect of the floor
PAIRS = ([("M5_floor", "M5_nofloor")] + [(f"{m}_R5", f"{m}_nofloor") for m in MODELS]
         + [(f"{m}_gain_floor", f"{m}_nofloor") for m in MODELS] + [(f"{v}_floor", f"{v}_nofloor") for v in PIDA_V])
CHECKED = {"M5_floor": ("r5", "M5"), **{f"{m}_R5": ("r5", m) for m in MODELS},
           **{f"{v}_nofloor": ("e2", v) for v in PIDA_V}}


@contextmanager
def without_floor(sim):
    floor = sim.cfg.get("output_floor_hu")
    sim.cfg["output_floor_hu"] = None
    try:
        yield
    finally:
        sim.cfg["output_floor_hu"] = floor


def read_csv(path):
    with open(path) as fh:
        return {r["patient"]: r for r in csv.DictReader(fh)}


def q(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size == 0:
        return {"median": float("nan"), "p10": float("nan"), "p90": float("nan"), "min": float("nan"),
                "max": float("nan"), "n": 0}
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def base_noises(p, sim, kernels):
    """Noise of every model before any gain, generated exactly as in R5 / E2P.2 / F6-F7 (same seeds)."""
    seed = stable_seed(p.pid, "validation")
    img, calib = p.ours(sim, DOSE_MAYO, seed)                                        # = R5 / E2P.2
    with without_floor(sim):
        img0 = sim.add_noise(p.full, p.sinos, calib["I0"], DOSE_MAYO, p.sp[0], p.sp[1], seed)
    above = img > FLOOR
    same = float(np.max(np.abs(img - img0)[above])) if above.any() else 0.0
    b = {"M5_floor": img - p.full, "M5_nofloor": img0 - p.full}
    del img, img0
    raw, _ = generate_m1_m4(sim, p.full, DOSE_MAYO, p.sinos, calib["I0"], p.sp[0], p.sp[1],
                             stable_seed(p.pid, "factorial"))
    for m in MODELS:
        b[f"{m}_floor"] = sim._finish(p.full, raw[m]) - p.full                      # = R5, before its gain
        with without_floor(sim):
            b[f"{m}_nofloor"] = sim._finish(p.full, raw[m]) - p.full
    del raw
    mo = lambda X: metrics(X, p.mk, p.sp[0], p.sp[1], corners=p.corners)          # noqa: E731
    m5 = mo(b["M5_floor"])
    kname, _ = P.map_kernel(p.tags.get("kernel"))
    H, W = p.full.shape[1:]
    field = P.unit_field_2d(kernels, kname, (H, W), p.sp[0], p.sp[1], stable_seed(p.pid, "PIDA"))
    mu = mo(P.add_pida_zhw(np.zeros_like(p.full), field, 1000.0) / 1000.0)
    rs = np.random.RandomState(stable_seed(p.pid, "PIDA_mag") & 0xFFFFFFFF)
    mags = {"PIDA_original": float(rs.uniform(50, 150)), "PIDA_global": m5["sigma_tissue"] / mu["sigma_tissue"],
            "PIDA_lung": m5["sigma_lung"] / mu["sigma_lung"]}                     # = E2P.2
    for v, mg in mags.items():
        b[v] = P.add_pida_zhw(p.full, field, mg) - p.full                           # before the PIDA_global gain
    p.sinos = None
    return b, same


def variants(p, sim, b, gain_r5, gain_nf, g_pida):
    yield "M5_floor", b["M5_floor"]
    yield "M5_nofloor", b["M5_nofloor"]
    for m in MODELS:
        yield f"{m}_R5", gain_r5[m] * b[f"{m}_floor"]
        Dn = gain_nf[m] * b[f"{m}_nofloor"]
        yield f"{m}_nofloor", Dn
        yield f"{m}_gain_floor", sim._finish(p.full, Dn) - p.full
    for v in PIDA_V:
        Dv = (g_pida if v == "PIDA_global" else 1.0) * b[v]
        yield f"{v}_nofloor", Dv
        yield f"{v}_floor", sim._finish(p.full, Dv) - p.full


def measure(p, D):
    mm = metrics(D, p.mk, p.sp[0], p.sp[1], corners=p.corners)
    c = compare(mm, p.m_mayo)
    tissue, lung, body, _ = p.mk
    img = p.full + D
    rnr = mm["sigma_lung"] / mm["sigma_tissue"] if mm["sigma_tissue"] > 0 else float("nan")
    rnr_m = p.m_mayo["sigma_lung"] / p.m_mayo["sigma_tissue"]
    return {"sigma_err_pct": c["sigma_err_pct"], "sigma_lung_err_pct": c["sigma_lung_err_pct"], "rnr": rnr,
            "rnr_err_pct": 100.0 * (rnr / rnr_m - 1.0), "sd_tissue_hu": mm["sigma_tissue"],
            "sd_lung_hu": mm["sigma_lung"],
            "lung_at_floor": float(np.mean(img[lung] <= FLOOR)) if lung.any() else float("nan"),
            "min_body_hu": float(img[body].min()) if body.any() else float("nan")}


def mayo_floor(p):
    tissue, lung, body, _ = p.mk
    low = p.full + p.D_mayo
    at_f, at_l = p.full <= FLOOR, low <= FLOOR
    fr = lambda a, m: float(a[m].mean()) if m.any() else float("nan")             # noqa: E731
    return {"full_min_hu": float(p.full.min()), "low_min_hu": float(low.min()),
            "low_min_body_hu": float(low[body].min()) if body.any() else float("nan"),
            "lung_at_floor_full": fr(at_f, lung), "lung_at_floor_low": fr(at_l, lung),
            "tissue_at_floor_low": fr(at_l, tissue), "body_at_floor_low": fr(at_l, body),
            "lung_noise_erased": fr(at_f & at_l, lung), "sd_lung_hu": p.m_mayo["sigma_lung"],
            "sd_tissue_hu": p.m_mayo["sigma_tissue"], "rnr": p.m_mayo["sigma_lung"] / p.m_mayo["sigma_tissue"]}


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
    out = os.path.join(a.results, "r9_floor")
    os.makedirs(out, exist_ok=True)
    r5 = json.load(open(os.path.join(a.results, "r5_m1_m4", "r5_summary.json")))
    e2 = json.load(open(os.path.join(a.results, "e2p2_pida", "e2p2_summary.json")))
    gain_r5, g_pida = r5["gain_tissue"], e2["gain_PIDA_global"]
    ref = {"r5": read_csv(os.path.join(a.results, "r5_m1_m4", "r5_patients.csv")),
           "e2": read_csv(os.path.join(a.results, "e2p2_pida", "e2p2_patients.csv"))}
    print(f"gains read: M1-M4 {gain_r5}, PIDA_global {g_pida:.4f}; {len(VARIANTS)} variants", flush=True)

    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    _, calib_ids, valid_ids = split_patients(a.mayo)
    if a.limit:
        calib_ids, valid_ids = calib_ids[: a.limit], valid_ids[: a.limit]
    t0 = time.time()
    tis = lambda p, D: metrics(D, p.mk, p.sp[0], p.sp[1], corners=p.corners)["sigma_tissue"]  # noqa: E731

    # ---- calibration patients: gains (R5 rule) and the floor of their Mayo images
    ratios = {"R5": {m: [] for m in MODELS}, "nofloor": {m: [] for m in MODELS}, "PIDA_global": []}
    rows, worst_same = [], 0.0
    for p in load_patients(a, calib_ids):
        b, same = base_noises(p, sim, a.kernels)
        worst_same = max(worst_same, same)
        st = p.m_mayo["sigma_tissue"]
        for m in MODELS:
            ratios["R5"][m].append(st / tis(p, b[f"{m}_floor"]))
            ratios["nofloor"][m].append(st / tis(p, b[f"{m}_nofloor"]))
        ratios["PIDA_global"].append(st / tis(p, b["PIDA_global"]))
        rows.append({"patient": p.pid, "set": "calibration", **{f"Mayo.{k}": v for k, v in mayo_floor(p).items()}})
        del b
    gain_re = {m: float(np.nanmedian(ratios["R5"][m])) for m in MODELS}
    gain_nf = {m: float(np.nanmedian(ratios["nofloor"][m])) for m in MODELS}
    g_re = float(np.nanmedian(ratios["PIDA_global"]))
    dev = {**{m: gain_re[m] / gain_r5[m] - 1.0 for m in MODELS}, "PIDA_global": g_re / g_pida - 1.0}
    print(f"gains recomputed on {len(ratios['PIDA_global'])} calibration patients: R5 order "
          f"{ {m: round(v, 4) for m, v in gain_re.items()} }, PIDA_global {g_re:.4f}; without the floor "
          f"{ {m: round(v, 4) for m, v in gain_nf.items()} }", flush=True)
    if a.limit:
        print("  (trial run: gain check skipped; the stored R5 / E2P.2 gains are used)", flush=True)
    elif max(abs(v) for v in dev.values()) > TOL_GAIN:
        sys.exit(f"STOP: recomputed gains differ from R5 / E2P.2: {dev}")

    # ---- test patients
    checks = []
    for i, p in enumerate(load_patients(a, valid_ids), 1):
        b, same = base_noises(p, sim, a.kernels)
        worst_same = max(worst_same, same)
        row = {"patient": p.pid, "set": "test", **{f"Mayo.{k}": v for k, v in mayo_floor(p).items()}}
        for name, D in variants(p, sim, b, gain_r5, gain_nf, g_pida):
            r = measure(p, D)
            row.update({f"{name}.{k}": v for k, v in r.items()})
            if name in CHECKED:
                src, col = CHECKED[name]
                for k in ("sigma_err_pct", "sigma_lung_err_pct"):
                    checks.append({"patient": p.pid, "variant": name, "key": k,
                                   "diff": r[k] - float(ref[src][p.pid][f"{col}.{k}"])})
        del b
        rows.append(row)
        bad = [c for c in checks if c["patient"] == p.pid and abs(c["diff"]) > TOL_PP]
        print(f"  [{i}/{len(valid_ids)}] {p.pid}: Mayo lung at floor {100 * row['Mayo.lung_at_floor_low']:.1f}% "
              f"(full dose {100 * row['Mayo.lung_at_floor_full']:.1f}%) | lung error M5 "
              f"{row['M5_floor.sigma_lung_err_pct']:+.1f}/{row['M5_nofloor.sigma_lung_err_pct']:+.1f} | M2 R5 "
              f"{row['M2_R5.sigma_lung_err_pct']:+.1f} nofloor {row['M2_nofloor.sigma_lung_err_pct']:+.1f} "
              f"gain_floor {row['M2_gain_floor.sigma_lung_err_pct']:+.1f} | PIDA_global "
              f"{row['PIDA_global_nofloor.sigma_lung_err_pct']:+.1f}/{row['PIDA_global_floor.sigma_lung_err_pct']:+.1f}"
              f" | check {'OK' if not bad and same <= TOL_HU else 'DIFFERENT'} | {time.time() - t0:.0f} s",
              flush=True)
        if bad:
            sys.exit(f"STOP: the generation does not reproduce R5/E2P.2: {[(c['variant'], c['key'], round(c['diff'], 4)) for c in bad]}")
        if same > TOL_HU:
            sys.exit(f"STOP: M5 without the floor differs from M5 above the floor by {same:.4f} HU")
    if worst_same > TOL_HU:
        sys.exit(f"STOP: M5 without the floor differs from M5 above the floor by {worst_same:.4f} HU")

    test = [r for r in rows if r["set"] == "test"]
    S = {"n_test": len(test), "n_calibration": len(rows) - len(test), "floor_threshold_hu": FLOOR,
         "gains": {"R5_read": gain_r5, "R5_recomputed": gain_re, "nofloor": gain_nf, "PIDA_global_read": g_pida,
                   "PIDA_global_recomputed": g_re, "relative_difference": dev, "gain_check": not a.limit},
         "mayo_floor_test": {k: q([r[f"Mayo.{k}"] for r in test]) for k in MAYO_KEYS},
         "mayo_floor_calibration": {k: q([r[f"Mayo.{k}"] for r in rows if r["set"] == "calibration"])
                                    for k in MAYO_KEYS},
         "variants": {}, "floor_effect_paired": {},
         "checks": {"n": len(checks), "max_abs_diff_pp": max(abs(c["diff"]) for c in checks),
                    "m5_nofloor_vs_floor_above_floor_max_hu": worst_same}}
    for v in VARIANTS:
        S["variants"][v] = {k: {"median": float(np.nanmedian([r[f"{v}.{k}"] for r in test])),
                                "CI95": boot_median([r[f"{v}.{k}"] for r in test]),
                                "p10_p90": [q([r[f"{v}.{k}"] for r in test])["p10"],
                                            q([r[f"{v}.{k}"] for r in test])["p90"]]} for k in KEYS}
    for after, before in PAIRS:
        S["floor_effect_paired"][f"{after} - {before}"] = {
            k: {"median": float(np.nanmedian(d)), "CI95": boot_median(d)}
            for k in ("sigma_err_pct", "sigma_lung_err_pct", "rnr_err_pct")
            for d in [[r[f"{after}.{k}"] - r[f"{before}.{k}"] for r in test]]}
    json.dump(S, open(os.path.join(out, "r9_summary.json"), "w"), indent=1)
    cols = list(dict.fromkeys(k for r in test + rows for k in r))
    with open(os.path.join(out, "r9_patients.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)

    mf = S["mayo_floor_test"]
    print(f"\nMayo images, {len(test)} test patients (median, p10-p90): minimum full dose {mf['full_min_hu']['median']:.0f}"
          f" HU, 10 % {mf['low_min_hu']['median']:.0f} HU; lung voxels at the floor: full dose "
          f"{100 * mf['lung_at_floor_full']['median']:.1f}%, 10 % {100 * mf['lung_at_floor_low']['median']:.1f}% "
          f"({100 * mf['lung_at_floor_low']['p10']:.1f}-{100 * mf['lung_at_floor_low']['p90']:.1f}%); "
          f"lung noise erased {100 * mf['lung_noise_erased']['median']:.1f}%; tissue at the floor "
          f"{100 * mf['tissue_at_floor_low']['median']:.2f}%")
    print(f"\n  {'variant':22s} {'tissue %':>9s} {'lung %':>9s} {'RNR %':>9s} {'lung@floor':>11s} {'min HU':>8s}")
    for v in VARIANTS:
        s = S["variants"][v]
        print(f"  {v:22s} {s['sigma_err_pct']['median']:+9.2f} {s['sigma_lung_err_pct']['median']:+9.2f} "
              f"{s['rnr_err_pct']['median']:+9.2f} {100 * s['lung_at_floor']['median']:10.1f}% "
              f"{s['min_body_hu']['median']:8.0f}")
    print(f"\nchecks: {S['checks']['n']} values, maximum difference {S['checks']['max_abs_diff_pp']:.4f} pp "
          f"(tolerance {TOL_PP}); M5 without the floor vs with it, above the floor: {worst_same:.4f} HU")
    print(f"DONE in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
