#!/usr/bin/env python3
"""Validation of the noise simulator on digital phantoms (no patient data).

Ground truth: a phantom "scanned" directly at dose fraction f (Poisson counts -> log -> FBP).
Test: start from the phantom scanned at full dose ("original"), insert noise with the simulator for
fraction f, and compare the noise level with the direct scan at f.

Checks (pass criteria written before running):
  T0  noise-free FBP is quantitatively right: mean HU in water within +-5 HU of the truth
  T1  inserted noise (I0 calibrated BLINDLY from the image)   : |sigma error| <= 5 % at every f
  T2  inserted noise with the true I0 (formula only)          : |sigma error| <= 5 % at every f
  T3  the original plan ("variant B": Poisson at f*I0 on top)  : expected ~ sqrt(1+f) too much noise
  T4  noise texture: radial NPS of inserted vs direct at f=0.25 : correlation >= 0.98 (reported)
Also prints the speed (seconds per slice) used for the GPU budget.

Usage:  python tests/test_phantom.py --out phantom_test_results   (GPU optional)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulator"))
from noise_simulator import SIMULATOR_VERSION, NoiseSimulator, hu_to_mu, nps_rois

FRACS = [1.0, 0.5, 0.25, 0.1]


def chest_phantom(n, px):
    c = (np.arange(n) - (n - 1) / 2.0) * px
    Y, X = np.meshgrid(c, c, indexing="ij")
    hu = np.full((n, n), -1000.0, dtype=np.float32)
    body = (X / 160.0) ** 2 + (Y / 115.0) ** 2 <= 1
    hu[body] = 40.0
    lungs = ((np.abs(X) - 75.0) / 45.0) ** 2 + (Y / 75.0) ** 2 <= 1
    hu[lungs] = -850.0
    hu[X ** 2 + (Y - 85.0) ** 2 <= 15.0 ** 2] = 400.0  # spine
    hu[(X - 75.0) ** 2 + (Y + 20.0) ** 2 <= 2.5 ** 2] = 0.0  # 5 mm nodule
    return hu, body & ~lungs


def water_phantom(n, px):
    c = (np.arange(n) - (n - 1) / 2.0) * px
    Y, X = np.meshgrid(c, c, indexing="ij")
    hu = np.full((n, n), -1000.0, dtype=np.float32)
    hu[X ** 2 + Y ** 2 <= 150.0 ** 2] = 0.0
    return hu


def erode(mask, r):
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    m = 1 - torch.nn.functional.max_pool2d(1 - m, 2 * r + 1, stride=1, padding=r)
    return m[0, 0].numpy() > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rezultate_test_fantoma")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reps", type=int, default=4, help="noise realisations per condition")
    ap.add_argument("--i0", type=float, default=2e5, help="true photons per unattenuated ray (centre)")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--px", type=float, default=0.7)
    ap.add_argument("--se2", type=float, default=100.0, help="T7: electronic noise variance (counts^2)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)  # noqa: E731

    sim = NoiseSimulator(device=dev)
    fb, n, px, R = sim.fb, a.n, a.px, a.reps
    mu_w = sim.cfg["mu_water_per_mm"]
    to_hu = lambda m: m * sim.hu_per_mu - 1000.0  # noqa: E731
    res = {"version": SIMULATOR_VERSION, "config": sim.cfg, "fbp_scale": fb.scale, "true_I0": a.i0, "reps": R}

    def acquire(p_clean, frac, seed):
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        flux = a.i0 * frac * fb.bowtie[None, None, :]
        lam = flux * torch.exp(-p_clean)
        cnt = torch.poisson(lam.expand(R, -1, -1).contiguous(), generator=g).clamp_min(1.0)
        return to_hu(fb.fbp(-torch.log(cnt / flux), n, n, px, px))  # (R,n,n)

    results = {}
    for ph_name in ("chest", "water"):
        if ph_name == "chest":
            truth, roi = chest_phantom(n, px)
            roi = erode(roi, 6)
        else:
            truth = water_phantom(n, px)
            c = (np.arange(n) - (n - 1) / 2.0) * px
            Yc, Xc = np.meshgrid(c, c, indexing="ij")
            roi = Xc ** 2 + Yc ** 2 <= 120.0 ** 2
        t_hu = torch.from_numpy(truth).to(dev)
        sync()
        t0 = time.time()
        p_clean = fb.forward(hu_to_mu(t_hu[None], mu_w), px, px)
        sync()
        t_fwd = time.time() - t0
        t0 = time.time()
        clean = to_hu(fb.fbp(p_clean, n, n, px, px))[0]
        sync()
        t_bp = time.time() - t0
        clean_np = clean.cpu().numpy()
        roi_t = torch.from_numpy(roi).to(dev)
        r = {"T0_mean_hu_roi": float(clean_np[roi].mean()), "T0_truth_hu_roi": float(truth[roi].mean()),
             "T0_rmse_hu_roi": float(np.sqrt(((clean_np - truth)[roi] ** 2).mean())),
             "seconds_forward_1slice": round(t_fwd, 3), "seconds_fbp_1slice": round(t_bp, 3)}

        def sigma(imgs):  # imgs (R,n,n) torch, noise = image - noise-free reconstruction
            d = (imgs - clean[None])[:, roi_t]
            return float(d.std(dim=1).mean())

        # direct acquisitions (truth)
        direct = {f: acquire(p_clean, f, 100 + int(1000 * f)) for f in FRACS}
        r["sigma_direct"] = {str(f): sigma(direct[f]) for f in FRACS}

        # the "original" scan: one full-dose acquisition, as the only thing the simulator sees
        orig = direct[1.0][0].cpu().numpy()
        sinos, calib = sim.project_volume(orig[None], px, px, log=lambda *_: None)
        i0_cal = calib["I0"]
        r["I0_calibrated_over_true"] = float(i0_cal[0] / a.i0)
        r["sigma_measured_hu_by_estimator"] = float(calib["sigma_measured_hu"][0])
        ins, ins_known, wrong = {}, {}, {}
        for f in FRACS:
            vals, vals_k, vals_w = [], [], []
            for k in range(R):
                vals.append(sim.add_noise(orig[None], sinos, i0_cal, f, px, px, seed=5000 + k)[0])
                vals_k.append(sim.add_noise(orig[None], sinos, np.array([a.i0]), f, px, px, seed=7000 + k)[0])
                vals_w.append(sim.add_noise(orig[None], sinos, np.array([a.i0]), f, px, px, seed=9000 + k,
                                            mode="full")[0])
            ins[f] = torch.from_numpy(np.stack(vals)).to(dev)
            ins_known[f] = torch.from_numpy(np.stack(vals_k)).to(dev)
            wrong[f] = torch.from_numpy(np.stack(vals_w)).to(dev)
        r["sigma_inserted_calibrated"] = {str(f): sigma(ins[f]) for f in FRACS}
        r["sigma_inserted_known_I0"] = {str(f): sigma(ins_known[f]) for f in FRACS}
        r["sigma_variant_B"] = {str(f): sigma(wrong[f]) for f in FRACS}
        for key in ("sigma_inserted_calibrated", "sigma_inserted_known_I0", "sigma_variant_B"):
            r[key.replace("sigma_", "err_pct_")] = {
                str(f): 100.0 * (r[key][str(f)] / r["sigma_direct"][str(f)] - 1.0) for f in FRACS}
        r["expected_variant_B_pct"] = {str(f): 100.0 * (math.sqrt(1 + f) - 1) for f in FRACS}

        if ph_name == "water":  # texture (TG-233 NPS, 64x64 ROIs in the water disk) + NPS integral + f=1 identity
            m3 = np.repeat(roi[None], R, axis=0)
            nd = (direct[0.25] - clean[None]).cpu().numpy()
            ni = (ins[0.25] - clean[None]).cpu().numpy()
            rd = nps_rois(nd, m3, px, roi=64)
            ri = nps_rois(ni, m3, px, roi=64, corners=rd["corners"])
            ok = np.isfinite(rd["nps"]) & np.isfinite(ri["nps"])
            r["T4_nps_correlation"] = float(np.corrcoef(rd["nps"][ok], ri["nps"][ok])[0, 1])
            r["T4_fmed_direct"], r["T4_fmed_inserted"] = rd["f_med"], ri["f_med"]
            r["T4_fmed_err_pct"] = 100.0 * (ri["f_med"] / rd["f_med"] - 1.0)
            r["T4_fpeak_direct"], r["T4_fpeak_inserted"] = rd["f_peak"], ri["f_peak"]
            r["nps_rois"] = rd["n_rois"]
            r["nps_freq_per_mm"] = rd["f"].tolist()
            r["nps_direct"] = rd["nps"].tolist()
            r["nps_inserted"] = ri["nps"].tolist()
            # T6: integral of the 2-D NPS equals the pixel variance of the same (mean-removed) ROIs
            added = ins[0.25].cpu().numpy() - orig[None]  # only the noise the simulator added
            ra = nps_rois(added, m3, px, roi=64, corners=rd["corners"])
            pv = np.mean([added[z, y: y + 64, x: x + 64].var() for z, y, x in rd["corners"]])
            r["T6_nps_integral_over_variance"] = float(ra["variance"] / pv)
            # T5: at full dose nothing is added -> the image must come back unchanged
            same = sim.add_noise(orig[None], sinos, i0_cal, 1.0, px, px, seed=1)[0]
            r["T5_full_dose_max_abs_diff_hu"] = float(np.abs(same - orig).max())
        results[ph_name] = r
        images = {"truth": truth, "original": orig, "inserted_0.1": ins[0.1][0].cpu().numpy(),
                  "direct_0.1": direct[0.1][0].cpu().numpy()}
        np.savez_compressed(os.path.join(a.out, f"imagini_{ph_name}.npz"), **images)

    # T7: electronic noise + angular tube-current modulation, both known (chest phantom). The "scanner" acquires
    # with Poisson counts + Gaussian electronic noise and a per-view tube current; the simulator gets the same
    # parameters and starts from the full-dose acquisition. Checked in both noise domains (log and counts).
    truth, roi = chest_phantom(n, px)
    roi_t = torch.from_numpy(erode(roi, 6)).to(dev)
    se2, tcm = a.se2, 0.5
    t_hu = torch.from_numpy(truth).to(dev)
    p_clean = fb.forward(hu_to_mu(t_hu[None], mu_w), px, px)
    clean = to_hu(fb.fbp(p_clean, n, n, px, px))[0]
    r7 = {"electronic_noise_var": se2, "tcm_strength": tcm}
    for domain in ("log", "counts"):
        sim7 = NoiseSimulator({"electronic_noise_var": se2, "tcm_strength": tcm, "noise_domain": domain}, device=dev)
        w = sim7.tcm_weight(p_clean)  # (1,V)

        def acquire7(frac, seed):
            g = torch.Generator(device=dev)
            g.manual_seed(seed)
            flux = a.i0 * frac * fb.bowtie[None, None, :] * w[:, :, None]
            lam = (flux * torch.exp(-p_clean)).expand(R, -1, -1).contiguous()
            cnt = torch.poisson(lam, generator=g) + math.sqrt(se2) * torch.randn(lam.shape, generator=g, device=dev)
            return to_hu(fb.fbp(-torch.log(cnt.clamp_min(1.0) / flux), n, n, px, px))

        direct7 = {f: acquire7(f, 300 + int(1000 * f)) for f in FRACS}
        orig7 = direct7[1.0][0].cpu().numpy()
        sinos7 = sim7.forward_volume(orig7[None], px, px, log=lambda *_: None)
        sd = lambda imgs: float((imgs - clean[None])[:, roi_t].std(dim=1).mean())  # noqa: E731
        errs, errs_q = {}, {}
        sim_q = NoiseSimulator({"electronic_noise_var": 0.0, "tcm_strength": 0.0}, device=dev)
        for f in FRACS[1:]:
            ins = np.stack([sim7.add_noise(orig7[None], sinos7, np.array([a.i0]), f, px, px, seed=11000 + k)[0]
                            for k in range(R)])
            insq = np.stack([sim_q.add_noise(orig7[None], sinos7, np.array([a.i0]), f, px, px, seed=12000 + k)[0]
                             for k in range(R)])
            s_dir = sd(direct7[f])
            errs[str(f)] = 100.0 * (sd(torch.from_numpy(ins).to(dev)) / s_dir - 1.0)
            errs_q[str(f)] = 100.0 * (sd(torch.from_numpy(insq).to(dev)) / s_dir - 1.0)
        r7[f"err_pct_{domain}"] = errs
        r7["err_pct_quantum_only_no_tcm"] = errs_q  # what v1 would do: shows why the two effects are needed
        del sim7, sim_q
    results["chest_electronic_tcm"] = r7

    # verdicts
    ch, wa = results["chest"], results["water"]
    verdict = {
        "T0_fbp_water_mean_within_5HU": abs(wa["T0_mean_hu_roi"] - wa["T0_truth_hu_roi"]) <= 5.0,
        "T1_calibrated_within_5pct": all(abs(v) <= 5.0 for ph in (ch, wa) for v in ph["err_pct_inserted_calibrated"].values()),
        "T2_known_I0_within_5pct": all(abs(v) <= 5.0 for ph in (ch, wa) for v in ph["err_pct_inserted_known_I0"].values()),
        "T4_nps_corr_ge_0.98_and_fmed_within_5pct": wa["T4_nps_correlation"] >= 0.98 and abs(wa["T4_fmed_err_pct"]) <= 5.0,
        "T5_full_dose_returns_original": wa["T5_full_dose_max_abs_diff_hu"] == 0.0,
        "T6_nps_integral_equals_variance_within_2pct": abs(wa["T6_nps_integral_over_variance"] - 1.0) <= 0.02,
        "T7_electronic_noise_and_tcm_within_5pct_log_and_counts": all(
            abs(v) <= 5.0 for d in ("log", "counts") for v in results["chest_electronic_tcm"][f"err_pct_{d}"].values()),
    }
    res["phantoms"] = results
    res["verdict"] = verdict
    sec = ch["seconds_forward_1slice"] + ch["seconds_fbp_1slice"]
    res["budget_note"] = (f"~{sec:.2f} s per slice for projection + one noise reconstruction (first call includes "
                          f"warm-up); LUNA16 has 227,225 slices")
    with open(os.path.join(a.out, "rezultate_test_fantoma.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    print(f"FBP scale factor: {fb.scale:.4f} (expected close to 1)")
    r7 = results["chest_electronic_tcm"]
    print(f"\n== T7: electronic noise (var {r7['electronic_noise_var']:g}) + angular TCM (s={r7['tcm_strength']}) ==")
    for k in ("err_pct_log", "err_pct_counts", "err_pct_quantum_only_no_tcm"):
        print(f"  {k:28s} " + " | ".join(f"{float(f) * 100:.0f}%: {v:+.1f}%" for f, v in r7[k].items()))
    for ph_name, r in results.items():
        if ph_name == "chest_electronic_tcm":
            continue
        print(f"\n== phantom: {ph_name} ==  noise-free FBP mean in ROI {r['T0_mean_hu_roi']:.1f} HU "
              f"(truth {r['T0_truth_hu_roi']:.1f}), RMSE {r['T0_rmse_hu_roi']:.1f} HU; "
              f"I0 calibrated/true = {r['I0_calibrated_over_true']:.3f}")
        print(f"{'dose':>6} {'direct':>8} {'inserted':>9} {'err%':>6} {'known I0':>9} {'err%':>6} {'var.B':>7} {'err%':>6} {'exp%':>5}")
        for f in FRACS:
            k = str(f)
            print(f"{f:>6g} {r['sigma_direct'][k]:8.2f} {r['sigma_inserted_calibrated'][k]:9.2f} "
                  f"{r['err_pct_inserted_calibrated'][k]:6.1f} {r['sigma_inserted_known_I0'][k]:9.2f} "
                  f"{r['err_pct_inserted_known_I0'][k]:6.1f} {r['sigma_variant_B'][k]:7.2f} "
                  f"{r['err_pct_variant_B'][k]:6.1f} {r['expected_variant_B_pct'][k]:5.0f}")
    print(f"\nNPS (water, 25%, {wa['nps_rois']} ROIs 64x64): correlation {wa['T4_nps_correlation']:.4f}, "
          f"f_med direct {wa['T4_fmed_direct']:.3f} vs inserted {wa['T4_fmed_inserted']:.3f} /mm "
          f"({wa['T4_fmed_err_pct']:+.1f}%), f_peak {wa['T4_fpeak_direct']:.3f} vs {wa['T4_fpeak_inserted']:.3f} /mm")
    print(f"NPS integral / variance: {wa['T6_nps_integral_over_variance']:.4f} | "
          f"full dose max |diff|: {wa['T5_full_dose_max_abs_diff_hu']} HU")
    print("\nVERDICT:")
    for k, v in verdict.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(res["budget_note"])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
        x = np.arange(len(FRACS))
        w = 0.2
        series = [("sigma_direct", "direct scan (truth)", "#52514e"),
                  ("sigma_inserted_calibrated", "inserted, I0 calibrated", "#2a78d6"),
                  ("sigma_inserted_known_I0", "inserted, true I0", "#1baf7a"),
                  ("sigma_variant_B", "original plan (variant B)", "#eb6834")]
        for i, (k, lab, col) in enumerate(series):
            ax[0].bar(x + (i - 1.5) * w, [ch[k][str(f)] for f in FRACS], w * 0.9, label=lab, color=col)
        ax[0].set_xticks(x, [f"{int(f * 100)}%" for f in FRACS])
        ax[0].set_ylabel("noise sigma in soft tissue (HU)")
        ax[0].set_title("Chest phantom: noise level")
        ax[0].legend(fontsize=8, frameon=False)
        ax[0].spines[["top", "right"]].set_visible(False)
        im = np.load(os.path.join(a.out, "imagini_chest.npz"))
        ax[1].imshow(np.hstack([im["inserted_0.1"], im["direct_0.1"]]), cmap="gray", vmin=-400, vmax=400)
        ax[1].set_title("10% dose: inserted (left) vs direct scan (right)")
        ax[1].axis("off")
        ax[2].plot(wa["nps_freq_per_mm"], wa["nps_direct"], color="#52514e", lw=2, label="direct scan")
        ax[2].plot(wa["nps_freq_per_mm"], wa["nps_inserted"], color="#2a78d6", lw=2, ls="--", label="inserted")
        ax[2].set_xlabel("spatial frequency (1/mm)")
        ax[2].set_ylabel("NPS (HU² mm²)")
        ax[2].set_title(f"Noise texture at 25% (corr {wa['T4_nps_correlation']:.3f})")
        ax[2].legend(frameon=False)
        ax[2].spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "test_fantoma.png"), dpi=150)
        print(f"Figure: {os.path.join(a.out, 'test_fantoma.png')}")
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {e})")


if __name__ == "__main__":
    main()
