#!/usr/bin/env python3
"""E4b: where the larger between-realization variability of the simulator comes from.

In E4 the between-realization SD of the noise was 1.3-1.9 times larger for the simulator than for direct acquisition.
Hypothesis: each realization calibrates I0 from a single noisy scan, and the error of this estimate adds to the
variability of the insertion. E4b separates the two sources:
  * direct       direct acquisition at dose f (the truth), as in E4;
  * sim_estimat  simulator with I0 estimated from the noisy scan of the realization (as in E4 and in production);
  * sim_oracol   simulator with the TRUE I0 (known from the phantom), everything else identical (same starting scan,
                 same noise seed). sim_estimat - sim_oracol = effect of the I0 estimate.
Same phantoms, doses, masks and seeds as E4 (functions imported from e4_phantom_monte_carlo.py), so direct and
sim_estimat must reproduce E4 (checked: mean tissue error within 0.01 points).
Reported per size and dose, for tissue and lung: full distribution over R realizations, per-realization error
(bias, SD, 95 % limits), between-realization SD per arm and their ratios, variance decomposition
var(sim_estimat) = var(sim_oracol) + var(I0) + 2 cov, and the relative I0 error.

Criterion fixed BEFORE running (3 Dec 2026): the hypothesis is supported if, for the medium and large phantoms,
SD(sim_oracol)/SD(direct) has a 95 % CI containing 1 OR is <= 1.2, while SD(sim_estimat)/SD(direct) stays > 1.2.

  python e4b_variability.py --reps 100 --out rezultate_e4b      # GPU, ~20-40 min
Outputs: <out>/e4b_rezumat.json, e4b_realizari.json (all values), e4b_distributii.png.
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
    return {"bias_pct": m, "sd_pct": s, "limite_acord_95_pct": [m - 1.96 * s, m + 1.96 * s],
            "percentile_2.5_25_50_75_97.5": [float(np.percentile(err, q)) for q in (2.5, 25, 50, 75, 97.5)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rezultate_e4b")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--i0", type=float, default=2e5)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--e4", default="rezultate_e4/e4_rezumat.json", help="for the check against E4")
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
    arms = ("direct", "sim_estimat", "sim_oracol")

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
                        "sim_estimat": sim.add_noise(orig[None], sinos, i0_est, f, px, px, seed=30_000 + k)[0],
                        "sim_oracol": sim.add_noise(orig[None], sinos, i0_true, f, px, px, seed=30_000 + k)[0]}
                for arm, im in imgs.items():
                    d = im - clean
                    st[arm][f].append(float(d[tis].std()))
                    sl[arm][f].append(float(d[lung].std()))
        out = {"eroare_I0_estimat_pct": describe(i0_err)}
        raw[sname] = {"eroare_I0_pct": i0_err}
        for f in FRACS:
            r = {}
            raw[sname][f"doza_{f:g}"] = {"tesut": {arm: st[arm][f] for arm in arms},
                                          "plaman": {arm: sl[arm][f] for arm in arms}}
            for reg, S in (("tesut", st), ("plaman", sl)):
                ref = float(np.mean(S["direct"][f]))
                e = {arm: 100 * (np.asarray(S[arm][f]) / ref - 1) for arm in arms}
                x = {"sigma_direct_medie_hu": ref}
                for arm in arms:
                    x[arm] = describe(e[arm])
                    x[arm]["sd_sigma_hu"] = float(np.std(S[arm][f], ddof=1))
                for arm in ("sim_estimat", "sim_oracol"):
                    v, ci = sd_ratio_ci(S[arm][f], S["direct"][f])
                    x[f"raport_SD_{arm}_fata_de_direct"] = v
                    x[f"raport_SD_{arm}_fata_de_direct_IC95"] = ci
                ve, vo = np.var(S["sim_estimat"][f], ddof=1), np.var(S["sim_oracol"][f], ddof=1)
                dI0 = np.asarray(S["sim_estimat"][f]) - np.asarray(S["sim_oracol"][f])
                x["descompunere_varianta"] = {
                    "var_sim_estimat": float(ve), "var_sim_oracol": float(vo), "var_efect_I0": float(np.var(dI0, ddof=1)),
                    "fractie_din_var_estimat_datorata_I0_pct": float(100 * (ve - vo) / ve) if ve > 0 else None,
                    "corelatie_eroare_I0_cu_sigma_sim": float(np.corrcoef(i0_err, S["sim_estimat"][f])[0, 1])}
                r[reg] = x
            if e4:  # direct and sim_estimat must reproduce E4
                e4_err = e4["sizes"][sname][f"doza_{f:g}"]["sim"]["eroare_tesut_pct"]
                r["verificare_E4"] = {"eroare_tesut_E4_pct": e4_err, "eroare_tesut_E4b_pct": r["tesut"]["sim_estimat"]["bias_pct"],
                                      "identic": bool(abs(e4_err - r["tesut"]["sim_estimat"]["bias_pct"]) < 0.01)}
            out[f"doza_{f:g}"] = r
        res["sizes"][sname] = out
        print(f"== phantom {sname} ({R} realizations, {time.time() - t0:.0f} s) | I0 error: "
              f"{out['eroare_I0_estimat_pct']['bias_pct']:+.2f} +/- {out['eroare_I0_estimat_pct']['sd_pct']:.2f} %", flush=True)
        for f in FRACS:
            t = out[f"doza_{f:g}"]["tesut"]
            print(f"   dose {f:g}: SD/direct estimated {t['raport_SD_sim_estimat_fata_de_direct']:.2f} "
                  f"{np.round(t['raport_SD_sim_estimat_fata_de_direct_IC95'], 2).tolist()} | oracol "
                  f"{t['raport_SD_sim_oracol_fata_de_direct']:.2f} {np.round(t['raport_SD_sim_oracol_fata_de_direct_IC95'], 2).tolist()}"
                  f" | fractie I0 {t['descompunere_varianta']['fractie_din_var_estimat_datorata_I0_pct']:.0f} %"
                  + (f" | E4 identic: {out[f'doza_{f:g}']['verificare_E4']['identic']}" if e4 else ""), flush=True)

    def supported(sname, f):
        t = res["sizes"][sname][f"doza_{f:g}"]["tesut"]
        lo, hi = t["raport_SD_sim_oracol_fata_de_direct_IC95"]
        return (lo <= 1.0 <= hi or t["raport_SD_sim_oracol_fata_de_direct"] <= 1.2) and t["raport_SD_sim_estimat_fata_de_direct"] > 1.2
    res["criteriu"] = {f"{s}_doza_{f:g}": supported(s, f) for s in ("mediu", "mare") for f in FRACS}
    res["verdict_ipoteza_I0"] = "sustinuta" if all(res["criteriu"].values()) else "nesustinuta (sau partial)"
    json.dump(res, open(os.path.join(a.out, "e4b_rezumat.json"), "w"), indent=1)
    json.dump(raw, open(os.path.join(a.out, "e4b_realizari.json"), "w"))
    print(f"\nhypothesis 'the extra variability comes from the I0 estimate': {res['verdict_ipoteza_I0']} {res['criteriu']}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(SIZES), len(FRACS), figsize=(12, 9), sharey="row")
        for i, s in enumerate(SIZES):
            for j, f in enumerate(FRACS):
                d = raw[s][f"doza_{f:g}"]["tesut"]
                ax[i, j].violinplot([d[arm] for arm in arms], showmedians=True)
                ax[i, j].set_xticks([1, 2, 3], ["direct", "sim (estimated I0)", "sim (true I0)"], fontsize=8)
                ax[i, j].set_title(f"phantom {s}, dose {f:g}", fontsize=9)
                if j == 0:
                    ax[i, j].set_ylabel("tissue noise (HU)")
        fig.suptitle(f"Noise distribution over {R} realizations")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "e4b_distributii.png"), dpi=150)
    except Exception as exc:  # the plot is optional
        print(f"(no plot: {exc})")


if __name__ == "__main__":
    main()
