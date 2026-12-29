"""The four image-domain noise models of the 2 x 2 factorial design.

                     uniform magnitude (stationary)    local magnitude (variance map)
   white texture     M1                                 M3
   NPS texture       M2                                 M4
   M5 = the projection-domain simulator (virtual sinogram), the reference.

All four models start from the SAME base random field w (same seed per scan and realization), so the factorial
contrasts do not mix model differences with realization differences:
   M1 = w,  M2 = F_NPS * w,  M3 = w x h,  M4 = (F_NPS * w) x h,
with h(x) = sqrt(v(x) / median_tissue(v)) the SD map of run_e2v.py (same function, backproject_variance).
Each model is then scaled per slice, with the same robust soft-tissue estimator, to the E2 target
sigma_measured * sigma_correction * sqrt(1/f' - 1) (f' from A5a), and correlated along z as all conditions.
The -1024 HU floor is NOT applied here (it is applied when writing, by sim._finish), so that it can be audited.

Differences from E2 / E2V (stated in the manuscript):
  * slices with too little soft tissue get the median scale of the volume for the SAME field w (E2/E2V drew a new
    field with seed + 1 there); otherwise the common field would be lost;
  * seed: stable(uid, "FACT", realization), not the E2/E2V seeds (new realizations).

The map: v(x) = sum_beta w_FBP(x,beta)^2 Var[p(beta, gamma(x,beta))], i.e. the backprojection of the projection
variance with the squared fan-beam weight 1/L^2. The ramp filter is NOT included (for channel-uncorrelated noise it
multiplies the variance by a roughly constant factor per view and smooths it slightly), so this is the "diagonal"
approximation of Sigma_x = B F Sigma_p F^T B^T, not the full formula. Only the SHAPE of the map is used
(normalised in soft tissue), not its level.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(HERE, "..", "simulator")
P9 = os.path.join(HERE, "..", "experiments", "07_control_experiments")   # run_e2v.backproject_variance
for _p in (SIM_DIR, P9):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODELS = ("M1", "M2", "M3", "M4")
# descriptions kept in Romanian, as stored in the result files: white = white, local map = local map
DESCRIPTION = {"M1": "white, stationary", "M2": "NPS, stationary", "M3": "white, local map", "M4": "NPS, local map"}


def nps_shaping(sim, vol_hu, px, py):
    """sqrt(NPS) measured in the scan's soft tissue (as add_noise_image_domain / E2V); None = too few ROIs."""
    import torch
    Z, H, W = vol_hu.shape
    r = sim.measure_scan_nps(vol_hu, px, py)["nps"]
    if r is None:
        return None
    fy, fx = np.fft.fftfreq(H, d=py), np.fft.fftfreq(W, d=px)
    frq = np.hypot(*np.meshgrid(fx, fy))
    ok = np.isfinite(r["nps"])
    prof = np.interp(frq, r["f"][ok], np.clip(r["nps"][ok], 0, None), right=0.0)
    return torch.from_numpy(np.sqrt(prof).astype(np.float32)).to(sim.device)


def sd_map_batch(sim, hu, p, i0, px, py, frac_map=0.1):
    """SD map h(x) for a batch of slices (the formula of run_e2v.noise_varmap)."""
    import torch
    from run_e2v import backproject_variance
    from noise_simulator import smooth_tissue_mask
    fb = sim.fb
    se2 = float(sim.cfg["electronic_noise_var"])
    b, H, W = hu.shape
    flux = i0[:, None, None] * fb.bowtie[None, None, :] * sim.tcm_weight(p)[:, :, None]
    e = torch.exp(p)
    var = (1.0 / frac_map - 1.0) * e / flux + se2 * (1.0 / frac_map ** 2 - 1.0) * e * e / (flux * flux)
    v = backproject_variance(fb, var, H, W, px, py)
    mask = smooth_tissue_mask(hu, sim.cfg["calibration"])
    sd = torch.sqrt(torch.clamp(v, min=0.0))
    for j in range(b):
        m = mask[j].to(sd.device) if mask[j].sum() > 0 else torch.ones_like(sd[j], dtype=torch.bool)
        sd[j] = sd[j] / torch.clamp(sd[j][m].median(), min=1e-12)
    return sd


def generate_m1_m4(sim, vol_hu, frac_tissue, sinos, i0, px, py, seed, models=MODELS):
    """Returns ({model: noise (Z,H,W) float32, correlated along z, NO floor}, info)."""
    import torch
    from noise_simulator import highpass, robust_sigma, smooth_tissue_mask
    cal = sim.cfg["calibration"]
    Z, H, W = vol_hu.shape
    dev = sim.device
    shaping = nps_shaping(sim, vol_hu, px, py)
    need_map = any(m in ("M3", "M4") for m in models)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    out = {m: np.empty((Z, H, W), dtype=np.float32) for m in models}
    scales = {m: np.full(Z, np.nan) for m in models}
    bs = int(sim.cfg["slice_batch"])
    fac = float(cal.get("sigma_correction", 1.0)) * math.sqrt(1.0 / frac_tissue - 1.0)
    for z0 in range(0, Z, bs):
        hu = torch.from_numpy(np.ascontiguousarray(vol_hu[z0: z0 + bs], dtype=np.float32)).to(dev)
        b = hu.shape[0]
        mask = smooth_tissue_mask(hu, cal)
        s_meas = robust_sigma(highpass(hu, cal["blur_sigma_px"]), mask, cal["min_pixels"])
        w = torch.randn((b, H, W), generator=gen, device=dev)          # COMMON base field
        wn = torch.fft.ifft2(torch.fft.fft2(w) * shaping[None]).real if shaping is not None else w
        h = None
        if need_map:
            p = torch.from_numpy(sinos[z0: z0 + b]).to(dev)
            ii = torch.from_numpy(np.asarray(i0[z0: z0 + b], dtype=np.float32)).to(dev)
            h = sd_map_batch(sim, hu, p, ii, px, py)
        fields = {"M1": w, "M2": wn, "M3": (w * h) if h is not None else None, "M4": (wn * h) if h is not None else None}
        for m in models:
            fld = fields[m]
            e_unit = robust_sigma(highpass(fld, cal["blur_sigma_px"]), mask, cal["min_pixels"])
            with np.errstate(divide="ignore", invalid="ignore"):
                sc = s_meas * fac / e_unit
            sc = np.where(np.isfinite(sc), sc, np.nan)
            scales[m][z0: z0 + b] = sc
            out[m][z0: z0 + b] = (fld * torch.from_numpy(np.nan_to_num(sc).astype(np.float32)).to(dev)[:, None, None]
                                  ).cpu().numpy()
            if np.isnan(sc).any():   # keep the unscaled field; the scale is applied below
                for j in np.where(np.isnan(sc))[0]:
                    out[m][z0 + j] = fld[j].cpu().numpy()
        del w, wn, h, fields
    info = {"texture": "nps" if shaping is not None else "white (too few ROIs; M2=M1, M4=M3)"}
    for m in models:
        bad = ~np.isfinite(scales[m])
        if bad.all():
            raise RuntimeError("no slice had enough soft tissue")
        if bad.any():
            med = float(np.median(scales[m][~bad]))
            out[m][bad] *= med
        info[f"slices_without_tissue_{m}"] = int(bad.sum())
        out[m] = sim._z_correlate(out[m])
    return out, info


def region_stats(noise, vol_hu, sim, region):
    """Mean, SD and skewness of the ADDED noise in a region, before and after the output floor (sim._finish),
    plus the fraction of clipped voxels. Every 2nd slice (enough for the statistics, twice as fast)."""
    clipped = sim._finish(vol_hu, noise) - vol_hu.astype(np.float32)
    sel = np.zeros(vol_hu.shape[0], bool)
    sel[::2] = True
    m = region & sel[:, None, None]
    if m.sum() < 1000:
        return None
    u, c = noise[m].astype(np.float64), clipped[m].astype(np.float64)
    img = vol_hu[m].astype(np.float64) + u

    def skew(x):
        s = x.std()
        return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 0 else float("nan")
    # the detector input (luna16_testing.py, ScaleIntensityRanged) is clipped to [-1024, 300] HU anyway: our -1024
    # floor is nearly redundant for the detector; the UPPER bound (300 HU) can saturate large noise in soft tissue.
    return {"n_voxels": int(m.sum()), "mean_before": float(u.mean()), "mean_after": float(c.mean()),
            "sd_before": float(u.std()), "sd_after": float(c.std()), "asym_before": skew(u), "asym_after": skew(c),
            "fraction_capped": float(np.mean(np.abs(c - u) > 0.5)),
            "fraction_below_-1024_detector": float(np.mean(img < -1024.0)),
            "fraction_above_300_detector": float(np.mean(img > 300.0))}


def kernel_bone(meta, uid):
    return str((meta.get(uid) or {}).get("kernel", "")).upper() == "BONE"


if __name__ == "__main__":
    print(__doc__)
    print("Function module; used by r3_factorial_luna16.py and r5_mayo_image_models.py.", file=sys.stderr)
    sys.exit(0 if os.path.exists(P9) else 1)
