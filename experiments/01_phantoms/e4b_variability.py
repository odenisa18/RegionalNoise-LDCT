#!/usr/bin/env python3
"""E4b: where the larger between-realization variability of the simulator comes from.

In E4 the between-realization SD of the noise was 1.3-1.9 times larger for the simulator than for direct acquisition.
Hypothesis: each realization calibrates I0 from a single noisy scan, and the error of this estimate adds to the
variability of the insertion. E4b separates the two sources:
  * direct       direct acquisition at dose f (the truth), as in E4;
  * sim_estimated  simulator with I0 estimated from the noisy scan of the realization (as in E4 and in production);
  * sim_oracle   simulator with the TRUE I0 (known from the phantom), everything else identical (same starting scan,
                 same noise seed). sim_estimated - sim_oracle = effect of the I0 estimate.
Same phantoms, doses, masks and seeds as E4 (functions imported from e4_phantom_monte_carlo.py), so direct and
sim_estimated must reproduce E4 (checked: mean tissue error within 0.01 points).
Reported per size and dose, for tissue and lung: full distribution over R realizations, per-realization error
(bias, SD, 95 % limits), between-realization SD per arm and their ratios, variance decomposition
var(sim_estimated) = var(sim_oracle) + var(I0) + 2 cov, and the relative I0 error.

Criterion fixed BEFORE running (3 Dec 2026): the hypothesis is supported if, for the medium and large phantoms,
SD(sim_oracle)/SD(direct) has a 95 % CI containing 1 OR is <= 1.2, while SD(sim_estimated)/SD(direct) stays > 1.2.

  python e4b_variability.py --reps 100 --out results_e4b      # GPU, ~20-40 min
Outputs: <out>/e4b_summary.json, e4b_realizations.json (all values), e4b_distributions.png.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from e4_phantom_monte_carlo import FRACS, SIZES, chest, erode
from noise_simulator import SIMULATOR_VERSION, NoiseSimulator, hu_to_mu


def sd_ratio_ci(a, b, n=2000, seed=0):
    """Ratio SD(a)/SD(b) with bootstrap 95% CI (a and b independent, resampled separately)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.array([rng.choice(a, len(a)).std(ddof=1) / rng.choice(b, len(b)).std(ddof=1) for _ in range(n)])
    r = r[np.isfinite(r)]  # with very few realizations a resample can have SD 0
    ci = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if r.size else [float("nan")] * 2
    return float(a.std(ddof=1) / b.std(ddof=1)), ci


def describe(err):
    err = np.asarray(err, float)
    m, s = float(err.mean()), float(err.std(ddof=1))
    return {"bias_pct": m, "sd_pct": s, "limits_agreement_95_pct": [m - 1.96 * s, m + 1.96 * s],
            "percentile_2.5_25_50_75_97.5": [float(np.percentile(err, q)) for q in (2.5, 25, 50, 75, 97.5)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_e4b")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--i0", type=float, default=2e5)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--e4", default="results_e4/e4_summary.json", help="for the check against E4")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    sim = NoiseSimulator(device=dev)
    fb, n, R = sim.fb, a.n, a.reps
    mu_w = sim.cfg["mu_water_per_mm"]
    to_hu = lambda m: m * sim.hu_per_mu - 1000.0  # noqa: E731
    e4 = json.load(open(a.e4)) if os.path.exists(a.e4) else None
    res = {"version": SIMULATOR_VERSION, "reps": R, "true_I0": a.i0, "sizes": {}}
    raw = {}
    arms = ("direct", "sim_estimated", "sim_oracle")

    for sname, (scale, px) in SIZES.items():
        t0 = time.time()
        truth, tis, lung, _ = chest(n, px, scale)
        tis, lung = erode(tis, 6), erode(lung, 3)
        p_clean = fb.forward(hu_to_mu(torch.from_numpy(truth).to(dev)[None], mu_w), px, px)
        clean = to_hu(fb.fbp(p_clean, n, n, px, px))[0].cpu().numpy()
        flux0 = a.i0 * fb.bowtie[None, :]

        def acquire(frac, seed):  # identical to E4
            g = torch.Generator(device=dev)
            g.manual_seed(seed)
            lam = flux0 * frac * torch.exp(-p_clean[0])
            cnt = torch.poisson(lam, generator=g).clamp_min(1.0)
            return to_hu(fb.fbp(-torch.log(cnt / (flux0 * frac))[None], n, n, px, px))[0].cpu().numpy()

        st = {arm: {f: [] for f in FRACS} for arm in arms}
        sl = {arm: {f: [] for f in FRACS} for arm in arms}
        i0_err = []
        for k in range(R):
            orig = acquire(1.0, 10_000 + k)
            sinos, calib = sim.project_volume(orig[None], px, px, log=lambda *_: None)
            i0_est = np.asarray(calib["I0"], dtype=np.float64)
            i0_true = np.full_like(i0_est, a.i0)
            i0_err.append(float(100 * (i0_est.mean() / a.i0 - 1)))
            for f in FRACS:
                imgs = {"direct": acquire(f, 20_000 + 1000 * int(f * 100) + k),
                        "sim_estimated": sim.add_noise(orig[None], sinos, i0_est, f, px, px, seed=30_000 + k)[0],
                        "sim_oracle": sim.add_noise(orig[None], sinos, i0_true, f, px, px, seed=30_000 + k)[0]}
                for arm, im in imgs.items():
                    d = im - clean
                    st[arm][f].append(float(d[tis].std()))
                    sl[arm][f].append(float(d[lung].std()))
        out = {"error_I0_estimated_pct": describe(i0_err)}
        raw[sname] = {"error_I0_pct": i0_err}
        for f in FRACS:
            r = {}
            raw[sname][f"dose_{f:g}"] = {"tissue": {arm: st[arm][f] for arm in arms},
                                          "lung": {arm: sl[arm][f] for arm in arms}}
            for reg, S in (("tissue", st), ("lung", sl)):
                ref = float(np.mean(S["direct"][f]))
                e = {arm: 100 * (np.asarray(S[arm][f]) / ref - 1) for arm in arms}
                x = {"sigma_direct_mean_hu": ref}
                for arm in arms:
                    x[arm] = describe(e[arm])
                    x[arm]["sd_sigma_hu"] = float(np.std(S[arm][f], ddof=1))
                for arm in ("sim_estimated", "sim_oracle"):
                    v, ci = sd_ratio_ci(S[arm][f], S["direct"][f])
                    x[f"ratio_SD_{arm}_vs_direct"] = v
                    x[f"ratio_SD_{arm}_vs_direct_CI95"] = ci
                ve, vo = np.var(S["sim_estimated"][f], ddof=1), np.var(S["sim_oracle"][f], ddof=1)
                dI0 = np.asarray(S["sim_estimated"][f]) - np.asarray(S["sim_oracle"][f])
                x["decomposition_variant"] = {
                    "var_sim_estimated": float(ve), "var_sim_oracle": float(vo), "var_effect_I0": float(np.var(dI0, ddof=1)),
                    "fraction_of_var_estimated_due_to_I0_pct": float(100 * (ve - vo) / ve) if ve > 0 else None,
                    "correlation_error_I0_with_sigma_sim": float(np.corrcoef(i0_err, S["sim_estimated"][f])[0, 1])}
                r[reg] = x
            if e4:  # direct and sim_estimated must reproduce E4
                e4_err = e4["sizes"][sname][f"dose_{f:g}"]["sim"]["error_tissue_pct"]
                r["check_E4"] = {"error_tissue_E4_pct": e4_err, "error_tissue_E4b_pct": r["tissue"]["sim_estimated"]["bias_pct"],
                                      "identical": bool(abs(e4_err - r["tissue"]["sim_estimated"]["bias_pct"]) < 0.01)}
            out[f"dose_{f:g}"] = r
        res["sizes"][sname] = out
        print(f"== phantom {sname} ({R} realizations, {time.time() - t0:.0f} s) | I0 error: "
              f"{out['error_I0_estimated_pct']['bias_pct']:+.2f} +/- {out['error_I0_estimated_pct']['sd_pct']:.2f} %", flush=True)
        for f in FRACS:
            t = out[f"dose_{f:g}"]["tissue"]
            print(f"   dose {f:g}: SD/direct estimated {t['ratio_SD_sim_estimated_vs_direct']:.2f} "
                  f"{np.round(t['ratio_SD_sim_estimated_vs_direct_CI95'], 2).tolist()} | oracle "
                  f"{t['ratio_SD_sim_oracle_vs_direct']:.2f} {np.round(t['ratio_SD_sim_oracle_vs_direct_CI95'], 2).tolist()}"
                  f" | I0 fraction {t['decomposition_variant']['fraction_of_var_estimated_due_to_I0_pct']:.0f} %"
                  + (f" | E4 identical: {out[f'dose_{f:g}']['check_E4']['identical']}" if e4 else ""), flush=True)

    def supported(sname, f):
        t = res["sizes"][sname][f"dose_{f:g}"]["tissue"]
        lo, hi = t["ratio_SD_sim_oracle_vs_direct_CI95"]
        return (lo <= 1.0 <= hi or t["ratio_SD_sim_oracle_vs_direct"] <= 1.2) and t["ratio_SD_sim_estimated_vs_direct"] > 1.2
    res["criterion"] = {f"{s}_dose_{f:g}": supported(s, f) for s in ("medium", "large") for f in FRACS}
    res["verdict_hypothesis_I0"] = "supported" if all(res["criterion"].values()) else "not supported (or partly)"
    json.dump(res, open(os.path.join(a.out, "e4b_summary.json"), "w"), indent=1)
    json.dump(raw, open(os.path.join(a.out, "e4b_realizations.json"), "w"))
    print(f"\nhypothesis 'the extra variability comes from the I0 estimate': {res['verdict_hypothesis_I0']} {res['criterion']}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(SIZES), len(FRACS), figsize=(12, 9), sharey="row")
        for i, s in enumerate(SIZES):
            for j, f in enumerate(FRACS):
                d = raw[s][f"dose_{f:g}"]["tissue"]
                ax[i, j].violinplot([d[arm] for arm in arms], showmedians=True)
                ax[i, j].set_xticks([1, 2, 3], ["direct", "sim (estimated I0)", "sim (true I0)"], fontsize=8)
                ax[i, j].set_title(f"phantom {s}, dose {f:g}", fontsize=9)
                if j == 0:
                    ax[i, j].set_ylabel("tissue noise (HU)")
        fig.suptitle(f"Noise distribution over {R} realizations")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "e4b_distributions.png"), dpi=150)
    except Exception as exc:  # the plot is optional
        print(f"(no plot: {exc})")


if __name__ == "__main__":
    main()
