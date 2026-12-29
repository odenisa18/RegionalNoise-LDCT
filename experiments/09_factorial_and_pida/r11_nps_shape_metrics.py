#!/usr/bin/env python3
"""R11: additional NPS metrics of the Mayo validation, from the radial NPS curves of f7_curves.json (written by
f6_f7_mayo_figures.py). CPU, seconds. Added 29 Dec 2026 at the request of the supervisor (descriptive, no rule).

The pre-specified texture criterion was the error of the NPS mean frequency (at most 5 %). This script reports what
that single number does not show, per patient against the Mayo reference and then as the median over patients
(10th-90th percentiles), for M5, M1-M4 and PIDA (patients with a valid NPS for all models, as Fig. 4; common bins):
  radial_corr              Pearson correlation of the radial NPS curve with the Mayo curve (distinct from the 2D NPS
                           correlation of Table 3; a correlation does not depend on the scale of the curve)
  variance_ratio           integral of the radial NPS, sum NPS(f) 2 pi f df over the common bins, model / Mayo
                           (the noise variance in the NPS regions, up to the last common bin)
  peak_ratio_abs           peak of the absolute curve, model / Mayo
  peak_ratio_norm          peak of the curve divided by its own integral, model / Mayo (shape only)
  peak_f_diff              frequency of the peak, model - Mayo (mm^-1)
  mean_f_err_pct           mean frequency of the radial NPS (weights NPS(f) 2 pi f), relative error (%)
  band_power_err_pct[b]    noise power in band b, model / Mayo - 1 (%), absolute NPS
  band_share_diff_pp[b]    share of the noise power in band b, model - Mayo (percentage points), normalized NPS
  wasserstein_mm-1         earth mover's distance between the normalized radial power distributions (mm^-1)
  total_variation          half the L1 distance between the same distributions (0 = identical, 1 = disjoint)
Bands (mm^-1): [0, 0.1), [0.1, 0.25), [0.25, 0.4), [0.4, last bin].
The NPS regions are 64 x 64 regions inside the body (lung and soft tissue), not the soft-tissue mask of the noise
error; the ordinary SD in the soft-tissue mask (sigma_tissue of f7_curves.json) is given as tissue_sd_ratio for
reference only. The same-region check of the NPS integral against the residual variance needs the images (E-C1).
Output: <out>/r11_nps.json

  python r11_nps_shape_metrics.py --f7 <.../f6_f7/f7_curves.json> --out <dir>
"""
import argparse
import json
import os

import numpy as np

MODELS = ["M5", "M1", "M2", "M3", "M4", "PIDA_global"]
BANDS = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.4), (0.4, np.inf)]


def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "n": int(v.size)}


def dist(nps, f, df):
    w = np.clip(nps, 0, None) * 2 * np.pi * f * df
    return w / w.sum(), w.sum()


def per_patient(ref, mod, f, df):
    pr, vr = dist(ref, f, df)
    pm, vm = dist(mod, f, df)
    cr, cm = np.cumsum(pr), np.cumsum(pm)
    o = {"radial_corr": float(np.corrcoef(ref, mod)[0, 1]),
         "variance_ratio": float(vm / vr),
         "peak_ratio_abs": float(mod.max() / ref.max()),
         "peak_ratio_norm": float((mod.max() / vm) / (ref.max() / vr)),
         "peak_f_diff": float(f[np.argmax(mod)] - f[np.argmax(ref)]),
         "mean_f_err_pct": float(100 * ((pm * f).sum() / (pr * f).sum() - 1)),
         "wasserstein_mm-1": float(np.sum(np.abs(cr - cm)) * df),
         "total_variation": float(0.5 * np.abs(pr - pm).sum())}
    for lo, hi in BANDS:
        b = (f >= lo) & (f < hi)
        name = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"{lo:g}-end"
        o[f"band_power_err_pct[{name}]"] = float(100 * ((pm[b].sum() * vm) / (pr[b].sum() * vr) - 1))
        o[f"band_share_diff_pp[{name}]"] = float(100 * (pm[b].sum() - pr[b].sum()))
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f7", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    f7 = json.load(open(a.f7))
    pats = sorted(f7)
    valid = [p for p in pats if all(len(f7[p][m]["nps"]) > 1 and np.isfinite(f7[p][m]["nps"]).all()
                                    for m in ["Mayo"] + MODELS)]
    L = min(len(f7[p]["Mayo"]["nps_f"]) for p in valid)
    f = np.asarray(f7[valid[0]]["Mayo"]["nps_f"][:L], float)
    df = float(f[1] - f[0])
    R = {"n_patients": len(valid), "n_bins": int(L), "f_last_bin": float(f[-1]), "bin_width": df,
         "bands_mm-1": [[lo, None if not np.isfinite(hi) else hi] for lo, hi in BANDS], "models": {}}
    for m in MODELS:
        rows = []
        for p in valid:
            ref = np.asarray(f7[p]["Mayo"]["nps"][:L], float)
            mod = np.asarray(f7[p][m]["nps"][:L], float)
            o = per_patient(ref, mod, f, df)
            st, sm = f7[p]["Mayo"].get("sigma_tissue"), f7[p][m].get("sigma_tissue")
            o["tissue_sd_ratio"] = float(sm / st) if st and sm else float("nan")
            rows.append(o)
        R["models"][m] = {k: q([r[k] for r in rows]) for k in rows[0]}
    json.dump(R, open(os.path.join(a.out, "r11_nps.json"), "w"), indent=1)
    keys = list(R["models"]["M5"])
    print(f"{R['n_patients']} patients, {L} bins up to {f[-1]:.3f} mm^-1; medians over patients")
    print(f"{'metric':34s}" + "".join(f"{m:>12s}" for m in MODELS))
    for k in keys:
        print(f"{k:34s}" + "".join(f"{R['models'][m][k]['median']:12.3f}" for m in MODELS))
    print(f"Written: {a.out}/r11_nps.json")


if __name__ == "__main__":
    main()
