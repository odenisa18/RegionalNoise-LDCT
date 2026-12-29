"""Scan-level noise measurement with the simulator's robust soft-tissue estimator.

Only this function is taken from the project's denoising module (the denoisers belong to a separate study).
"""
import numpy as np
import torch


def measure_noise_hu(vol_hu, sim):
    """Noise of a scan (HU): robust SD of the high-pass image in soft tissue, median over slices."""
    from noise_simulator import highpass, robust_sigma, smooth_tissue_mask
    cal = sim.cfg["calibration"]
    vals = []
    for z0 in range(0, vol_hu.shape[0], 16):
        hu = torch.from_numpy(np.ascontiguousarray(vol_hu[z0: z0 + 16], dtype=np.float32)).to(sim.device)
        vals.append(robust_sigma(highpass(hu, cal["blur_sigma_px"]), smooth_tissue_mask(hu, cal), cal["min_pixels"]))
    v = np.concatenate(vals)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
