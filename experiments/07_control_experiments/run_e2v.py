#!/usr/bin/env python3
"""E2V: image-domain comparator WITH a local variance map (Divel & Pelc 2020 style), fixed 9 Dec 2026, BEFORE running.

Why: E2/E2R/E2L compare our simulator with a STATIONARY image-domain noise calibrated on soft tissue, which puts too
much noise in the lung; modern image-domain methods modulate the noise with a local variance map.
Condition E2V_nps_d10 (10 %, all 888 scans, exactly the step-4 chain):
  1. texture: as E2 (white noise filtered with sqrt(NPS) measured in the scan's soft tissue);
  2. per-slice variance map v(x) = sum_beta w(x,beta)^2 * var(beta, gamma(x,beta)), var = (1/f - 1) e^p / flux
     (+ electronic term), p = noise-free projection of the image (same geometry, bowtie and I0 as the simulator),
     w = 1/L^2 the fan-beam FBP weight: the Divel & Pelc approximation of the FBP variance; no noise is reconstructed;
  3. noise = texture x sqrt(v(x) / median_tissue(v)), scaled per slice so that the TISSUE noise equals E2
     (total sigma measured in A5a, f' = sigma_0^2 / sigma_10^2) -> E2V differs from E2 only by the map;
  4. z-correlation and the -1024 HU floor as for all conditions.
Seed: stable(uid, "E2Vnps", round(f', 6)).

Interpretation rule (fixed 9 Dec 2026, before running; same form as E2L, see PRESPECIFIED_RULES.md):
  Delta_V = DeltaCPM(E2V - dose_10) in the <=150 HU stratum (a7_strata_experiments.py), R = Delta_V / Delta_E2,
  Delta_E2 = -0.0306 (E2 NPS - dose_10, same stratum).
    - 95% CI contains 0              -> the variance map removes the difference (the problem is stationarity);
    - upper limit < 0 and R < 0.5    -> the map strongly reduces the difference, a smaller effect remains;
    - upper limit < 0 and R >= 0.5   -> even with the map the comparator does not reproduce the simulator;
    - lower limit > 0                -> E2V less harmful than the simulator; reported as such.
  All 888 scans: descriptive.

  python run_e2v.py                    # GPU, ~8-10 h (one projection per scan)
  python run_e2v.py --test-synthetic    # quick CPU test on a phantom (no data, no detector)
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.normpath(os.path.join(HERE, "..", "03_luna16_detection"))
P2 = os.path.normpath(os.path.join(HERE, "..", "02_mayo_validation"))
P6 = os.path.normpath(os.path.join(HERE, "..", "..", "evaluation"))  # noise_measurement.py
F = 0.1
COND, TAG = "E2V_nps_d10", "E2Vnps"
COMPARE = [("dose_10", COND), ("original", COND), ("E2_nps_d10", COND), ("E1_sino_d10_s2", COND)]


def backproject_variance(fb, var_sino, H, W, px, py):
    """v(x) = sum_beta (1/L^2)^2 * var(beta, gamma(x,beta)) * dbeta  (FBP variance approximation, Divel & Pelc).
    Only the SHAPE matters (normalised in tissue), so the filter constants are not needed."""
    import torch
    import torch.nn.functional as Fn
    B = var_sino.shape[0]
    ys = (torch.arange(H, device=fb.device, dtype=torch.float32) - (H - 1) / 2.0) * py
    xs = (torch.arange(W, device=fb.device, dtype=torch.float32) - (W - 1) / 2.0) * px
    Yg, Xg = torch.meshgrid(ys, xs, indexing="ij")
    img = torch.zeros(B, H, W, device=fb.device, dtype=torch.float32)
    for v0 in range(0, fb.V, fb.chunk_bp):
        b = fb.beta[v0: v0 + fb.chunk_bp]
        C = b.shape[0]
        cb, sb = torch.cos(b)[:, None, None], torch.sin(b)[:, None, None]
        a_ = fb.D - (Xg[None] * cb + Yg[None] * sb)
        b_ = -Xg[None] * sb + Yg[None] * cb
        gam = torch.atan2(b_, a_)
        inv_l2 = 1.0 / (a_ * a_ + b_ * b_)
        gx = (gam / fb.alpha + (fb.K - 1) / 2.0) / (fb.K - 1) * 2.0 - 1.0
        grid = torch.stack((gx, torch.zeros_like(gx)), dim=-1)
        inp = var_sino[:, v0: v0 + C].permute(1, 0, 2).unsqueeze(2).contiguous()
        s = Fn.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        img += (s * (inv_l2 * inv_l2)[:, None]).sum(0)
    return img * fb.dbeta


def noise_varmap(sim, vol_hu, frac_tissue, sinos, i0, px, py, seed, frac_map=F):
    """E2V noise (no floor; _z_correlate is applied). Returns (noise, info)."""
    import torch
    from noise_simulator import highpass, robust_sigma, smooth_tissue_mask
    cal = sim.cfg["calibration"]
    fb = sim.fb
    Z, H, W = vol_hu.shape
    dev = sim.device
    se2 = float(sim.cfg["electronic_noise_var"])
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    r = sim.measure_scan_nps(vol_hu, px, py)["nps"]  # same texture as E2
    shaping = None
    if r is not None:
        fy, fx = np.fft.fftfreq(H, d=py), np.fft.fftfreq(W, d=px)
        frq = np.hypot(*np.meshgrid(fx, fy))
        ok = np.isfinite(r["nps"])
        prof = np.interp(frq, r["f"][ok], np.clip(r["nps"][ok], 0, None), right=0.0)
        shaping = torch.from_numpy(np.sqrt(prof).astype(np.float32)).to(dev)
    noise = np.empty((Z, H, W), dtype=np.float32)
    scales = np.full(Z, np.nan)
    bs = int(sim.cfg["slice_batch"])
    for z0 in range(0, Z, bs):
        hu = torch.from_numpy(np.ascontiguousarray(vol_hu[z0: z0 + bs], dtype=np.float32)).to(dev)
        b = hu.shape[0]
        p = torch.from_numpy(sinos[z0: z0 + b]).to(dev)
        ii = torch.from_numpy(np.asarray(i0[z0: z0 + b], dtype=np.float32)).to(dev)
        flux = ii[:, None, None] * fb.bowtie[None, None, :] * sim.tcm_weight(p)[:, :, None]
        e = torch.exp(p)
        var = (1.0 / frac_map - 1.0) * e / flux + se2 * (1.0 / frac_map ** 2 - 1.0) * e * e / (flux * flux)
        v = backproject_variance(fb, var, H, W, px, py)
        mask = smooth_tissue_mask(hu, cal)
        sd_map = torch.sqrt(torch.clamp(v, min=0.0))
        for j in range(b):
            m = mask[j].to(dev) if mask[j].sum() > 0 else torch.ones_like(sd_map[j], dtype=torch.bool)
            sd_map[j] = sd_map[j] / torch.clamp(sd_map[j][m].median(), min=1e-12)
        s_meas = robust_sigma(highpass(hu, cal["blur_sigma_px"]), mask, cal["min_pixels"])
        w = torch.randn((b, H, W), generator=gen, device=dev)
        if shaping is not None:
            w = torch.fft.ifft2(torch.fft.fft2(w) * shaping[None]).real
        w = w * sd_map
        e_unit = robust_sigma(highpass(w, cal["blur_sigma_px"]), mask, cal["min_pixels"])
        target = s_meas * float(cal.get("sigma_correction", 1.0)) * math.sqrt(1.0 / frac_tissue - 1.0)
        sc = np.where(np.isfinite(target / e_unit), target / e_unit, np.nan)
        scales[z0: z0 + b] = sc
        noise[z0: z0 + b] = (w * torch.from_numpy(np.nan_to_num(sc).astype(np.float32)).to(dev)[:, None, None]).cpu().numpy()
    bad = ~np.isfinite(scales)
    if bad.all():
        raise RuntimeError("no slice had enough soft tissue")
    if bad.any():  # slices without soft tissue: median scale of the volume, same map (regenerated with another seed)
        med = float(np.median(scales[~bad]))
        g2 = torch.Generator(device=dev)
        g2.manual_seed(int(seed) + 1)
        for z in np.where(bad)[0]:
            p = torch.from_numpy(sinos[z: z + 1]).to(dev)
            ii = torch.tensor([float(i0[z])], device=dev)
            flux = ii[:, None, None] * fb.bowtie[None, None, :] * sim.tcm_weight(p)[:, :, None]
            e = torch.exp(p)
            var = (1.0 / frac_map - 1.0) * e / flux + se2 * (1.0 / frac_map ** 2 - 1.0) * e * e / (flux * flux)
            sd = torch.sqrt(torch.clamp(backproject_variance(fb, var, H, W, px, py)[0], min=0.0))
            sd = sd / torch.clamp(sd[sd > 0].median(), min=1e-12) if (sd > 0).any() else torch.ones_like(sd)
            w = torch.randn((1, H, W), generator=g2, device=dev)
            if shaping is not None:
                w = torch.fft.ifft2(torch.fft.fft2(w) * shaping[None]).real
            noise[z] = (w[0] * sd * med).cpu().numpy()
    return sim._z_correlate(noise), {"slices_without_tissue": int(bad.sum()), "texture": "nps" if shaping is not None
                                     else "white (too few ROIs)"}


def test_synthetic():
    """Elliptical phantom with lungs: E2V must put less noise in the lung than E2 (stationary) and be closer to our
    simulator. Functional check only; not a result."""
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "simulator")))
    from noise_simulator import NoiseSimulator, merge_config
    cfgp = os.path.join(P2, "results_mayo", "calibration", "config_calibrated_mayo.json")
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    cfg.pop("_calibration_info", None)
    cfg.setdefault("geometry", {}).update({"n_views": 288, "n_det": 368})
    sim = NoiseSimulator(merge_config(cfg), device="cpu")
    Z, H, W, px = 6, 192, 192, 1.6
    yy, xx = np.mgrid[:H, :W]
    yy, xx = (yy - H / 2) * px, (xx - W / 2) * px
    body = (xx / 140) ** 2 + (yy / 105) ** 2 <= 1
    lungs = (((xx - 55) / 40) ** 2 + (yy / 65) ** 2 <= 1) | (((xx + 55) / 40) ** 2 + (yy / 65) ** 2 <= 1)
    sl = np.where(body, 40.0, -1000.0)
    sl[lungs] = -850.0
    rng = np.random.default_rng(0)
    vol = np.stack([sl + rng.normal(0, 12, sl.shape) * body for _ in range(Z)]).astype(np.float32)
    sinos, calib = sim.project_volume(vol, px, px, log=lambda *_: None)
    n_sim = sim.add_noise(vol, sinos, calib["I0"], F, px, px, 1) - vol
    floor = sim.cfg.get("output_floor_hu")
    sim.cfg["output_floor_hu"] = None
    n_e2 = sim.add_noise_image_domain(vol, F, px, px, 2, texture="nps") - vol
    sim.cfg["output_floor_hu"] = floor
    n_v, info = noise_varmap(sim, vol, F, sinos, calib["I0"], px, px, 3)
    tis = body & ~lungs
    tis = np.broadcast_to(tis, vol.shape)
    lu = np.broadcast_to(lungs, vol.shape)
    for name, n in (("M5 (sinogram)", n_sim), ("E2 stationary", n_e2), ("E2V map", n_v)):
        print(f"  {name:16s} tissue {n[tis].std():7.1f} HU | lung {n[lu].std():7.1f} HU | lung/tissue "
              f"{n[lu].std() / n[tis].std():.3f}")
    print("  info:", info)
    r_sim = n_sim[lu].std() / n_sim[tis].std()
    r_e2 = n_e2[lu].std() / n_e2[tis].std()
    r_v = n_v[lu].std() / n_v[tis].std()
    ok = abs(r_v - r_sim) < abs(r_e2 - r_sim)
    print(f"TEST {'OK' if ok else 'FAILED'}: lung/tissue ratio of E2V ({r_v:.3f}) closer to the simulator "
          f"({r_sim:.3f}) than E2 ({r_e2:.3f})")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--test-synthetic", action="store_true")
    a = ap.parse_args()
    if a.test_synthetic:
        sys.exit(0 if test_synthetic() else 1)

    sys.path.insert(0, P3)
    from common import PROJECT, CFG, CONFIG_NOISE, ORIG, SIM_DIR, T, stable
    from run_experiments import frac_for, run, write_like
    import SimpleITK as sitk
    import torch
    sys.path.insert(0, SIM_DIR)
    sys.path.insert(0, P2)
    sys.path.insert(0, P6)
    from noise_simulator import NoiseSimulator, merge_config
    from compare_with_mayo import masks
    from noise_measurement import measure_noise_hu
    from run_e5_e2l import region_sigma
    STEP4, STEP5, STEP9 = f"{PROJECT}/results/step4", f"{PROJECT}/results/step5", f"{PROJECT}/results/step9"

    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    floor = sim.cfg.get("output_floor_hu")
    mz_p = os.path.join(STEP5, "noise_simulated_measured.json")
    if not os.path.exists(mz_p):
        sys.exit("missing noise_simulated_measured.json (A5a)")
    mz = json.load(open(mz_p))["scans"]
    meta = json.load(open(os.path.join(STEP5, "metadata_dicom.json")))
    allscans = json.load(open(os.path.join(STEP4, "selections", "all_888.json")))["scans"]
    for s in allscans:
        s["fold"] = int(s["fold"])
    py = sys.executable
    t_all = time.time()
    c = COND
    for k in a.folds:
        part = [s for s in allscans if s["fold"] == k]
        if not part:
            continue
        if os.path.exists(os.path.join(STEP4, c, "detection", f"result_fold{k}.csv")):
            print(f"== fold {k}: done", flush=True)
            continue
        t0 = time.time()
        print(f"\n== fold {k}: {len(part)} scans", flush=True)
        nat, res = os.path.join(STEP4, c, "native"), os.path.join(STEP4, c, "resampled")
        os.makedirs(nat, exist_ok=True)
        info_p = os.path.join(STEP4, c, "generation_info.json")
        info = json.load(open(info_p)) if os.path.exists(info_p) else {}
        for i, s in enumerate(part, 1):
            uid = s["uid"]
            if os.path.exists(os.path.join(res, uid, uid + ".nii.gz")) or os.path.exists(os.path.join(nat, uid + ".mhd")):
                continue
            t1 = time.time()
            ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
            vol = sitk.GetArrayFromImage(ref).astype(np.float32)
            sx, sy, _ = ref.GetSpacing()
            s10 = mz.get(uid, {}).get("sigma_d0.1", np.nan)
            sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
            sim.cfg["output_floor_hu"] = None
            try:
                n_sim = sim.add_noise(vol, sinos, calib["I0"], F, sx, sy, stable(uid, "pas3", F)) - vol
            finally:
                sim.cfg["output_floor_hu"] = floor
            chk = measure_noise_hu(sim._finish(vol, n_sim), sim) / s10 if np.isfinite(s10) else np.nan
            fp = frac_for({"mod": "nps", "f": F}, uid, meta, mz)  # EXACTLY the E2 fraction (same tissue noise)
            seed = stable(uid, TAG, round(fp, 6))
            n_v, vinfo = noise_varmap(sim, vol, fp, sinos, calib["I0"], sx, sy, seed)
            del sinos
            tissue, lung, _, _ = masks(vol)
            sl_s, st_s = region_sigma(n_sim, lung), region_sigma(n_sim, tissue)
            sl_v, st_v = region_sigma(n_v, lung), region_sigma(n_v, tissue)
            write_like(sim._finish(vol, n_v), ref, os.path.join(nat, uid + ".mhd"), sitk)
            info[uid] = dict(vinfo, f_E2=fp, seed=int(seed), check_10_vs_a5a=chk,
                             sigma_lung_ours=sl_s, sigma_lung_E2V=sl_v, sigma_tissue_ours=st_s, sigma_tissue_E2V=st_v)
            rl = sl_v / sl_s if sl_s > 0 else float("nan")
            rt = st_v / st_s if st_s > 0 else float("nan")
            del vol, n_sim, n_v
            torch.cuda.empty_cache()
            print(f"  [{i}/{len(part)}] {uid[-12:]} check 10% {chk:.4f} | lung E2V/M5 {rl:.3f} | tissue E2V/M5 "
                  f"{rt:.3f} | {time.time() - t1:.0f} s", flush=True)
        json.dump(info, open(info_p, "w"), indent=1)
        todo = [s["uid"] for s in part if os.path.exists(os.path.join(nat, s["uid"] + ".mhd"))
                and not os.path.exists(os.path.join(res, s["uid"], s["uid"] + ".nii.gz"))]
        if todo:
            os.makedirs(res, exist_ok=True)
            lst = os.path.join(STEP4, c, "list_resampling.json")
            json.dump({"training": [{"box": [], "image": f"{u}.mhd", "label": []} for u in todo], "validation": []},
                      open(lst, "w"), indent=1)
            env = os.path.join(STEP4, c, "environment_prepare.json")
            json.dump({"orig_data_base_dir": nat + "/", "data_base_dir": res + "/", "data_list_file_path": lst},
                      open(env, "w"), indent=1)
            run([py, "luna16_prepare_images.py", "-e", env, "-c", CFG], cwd=T)
            for u in todo:
                for ext in (".mhd", ".raw"):
                    if os.path.exists(os.path.join(nat, u + ext)):
                        os.remove(os.path.join(nat, u + ext))
        sel_dir = os.path.join(STEP4, c, "selections")
        os.makedirs(sel_dir, exist_ok=True)
        sel = os.path.join(sel_dir, f"fold{k}.json")
        json.dump({"scans": part}, open(sel, "w"))
        run([py, os.path.join(P3, "detect.py"), "--selection", sel, "--condition", c, "--out", STEP4, "--bootstrap", "0"])
        for s in part:
            shutil.rmtree(os.path.join(res, s["uid"]), ignore_errors=True)
        print(f"== fold {k} finished in {(time.time() - t0) / 60:.0f} min", flush=True)
    if set(a.folds) != set(range(10)):
        return
    det = os.path.join(STEP4, c, "detection")
    with open(os.path.join(det, "result_all.csv"), "w", newline="") as fo:
        first = True
        for kk in range(10):
            p = os.path.join(det, f"result_fold{kk}.csv")
            if not os.path.exists(p):
                continue
            lines = open(p).readlines()
            fo.writelines(lines if first else lines[1:])
            first = False
    open(os.path.join(det, "seriesuids.csv"), "w").write("\n".join(s["uid"] for s in allscans) + "\n")
    inf = json.load(open(os.path.join(STEP4, c, "generation_info.json")))
    v = np.array([x["check_10_vs_a5a"] for x in inf.values()], float)
    rl = np.array([x["sigma_lung_E2V"] / x["sigma_lung_ours"] for x in inf.values()
                   if x["sigma_lung_ours"] and np.isfinite(x["sigma_lung_ours"])], float)
    rt = np.array([x["sigma_tissue_E2V"] / x["sigma_tissue_ours"] for x in inf.values()
                   if x["sigma_tissue_ours"] and np.isfinite(x["sigma_tissue_ours"])], float)
    print(f"{c}: {len(inf)} scans | check 10 % / A5a median {np.nanmedian(v):.4f} (min {np.nanmin(v):.4f}, "
          f"max {np.nanmax(v):.4f}) | lung noise E2V/M5 median {np.nanmedian(rl):.3f} (p10-p90 "
          f"{np.nanpercentile(rl, 10):.3f}-{np.nanpercentile(rl, 90):.3f}) | tissue E2V/M5 {np.nanmedian(rt):.3f}",
          flush=True)
    os.makedirs(STEP9, exist_ok=True)
    full = os.path.join(STEP4, "selections", "all_888.json")
    for x in {y for p in COMPARE for y in p}:
        if not os.path.exists(os.path.join(STEP9, x)):
            os.symlink(os.path.join(STEP4, x), os.path.join(STEP9, x))
    for A, B in COMPARE:
        if not os.path.exists(os.path.join(STEP4, A, "detection", "result_all.csv")):
            print(f"(missing {A}: comparison skipped)")
            continue
        run([py, os.path.join(P3, "compare_conditions.py"), "--selection", full, "--conditions", A, B, "--out", STEP9,
             "--bootstrap", str(a.bootstrap)])
    print(f"\nE2V DONE in {(time.time() - t_all) / 3600:.1f} h -> comparisons in {STEP9}")


if __name__ == "__main__":
    main()
