#!/usr/bin/env python3
"""Functional test (CPU, no data, a few seconds): M1-M4 and PIDA on an elliptical phantom with lungs.

Checks: (1) the robust soft-tissue noise is about the same for M1-M4 (same target);
(2) lung / tissue SD ratio: M3, M4 < M1, M2, and M4 closer to the projection-domain simulator than M2;
(3) M1/M3 and M2/M4 share the base field: correlation > 0.5; (4) PIDA: identical slices (z-correlation = 1).
Not a result of the paper. Run: python tests/test_image_domain_models.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
SIM = os.path.join(ROOT, "simulator")
NM = os.path.join(ROOT, "noise_models")
P9 = os.path.join(ROOT, "experiments", "07_control_experiments")
for p in (SIM, P9, NM):
    sys.path.insert(0, p)


def main():
    import torch
    from image_domain_models import MODELE, genereaza_m1_m4
    from noise_simulator import NoiseSimulator, highpass, merge_config, robust_sigma, smooth_tissue_mask
    import pida_dicaugment as P
    cfgp = os.path.join(ROOT, "configs", "simulator_mayo_calibrated.json")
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
    n_sim = sim.add_noise(vol, sinos, calib["I0"], 0.1, px, px, 1) - vol
    noises, info = genereaza_m1_m4(sim, vol, 0.1, sinos, calib["I0"], px, px, 7)
    tis = np.broadcast_to(body & ~lungs, vol.shape)
    lu = np.broadcast_to(lungs, vol.shape)
    cal = sim.cfg["calibration"]
    mask = smooth_tissue_mask(torch.from_numpy(vol), cal)

    def robust(n):
        return float(np.nanmedian(robust_sigma(highpass(torch.from_numpy(np.ascontiguousarray(n)), cal["blur_sigma_px"]),
                                               mask, cal["min_pixels"])))
    print(f"  info: {info}")
    r_sim = n_sim[lu].std() / n_sim[tis].std()
    print(f"  M5 (sinogram)  tissue robust {robust(n_sim):6.1f} | lung/tissue {r_sim:.3f}")
    rr, rob = {}, {}
    for m in MODELE:
        n = noises[m]
        rr[m] = n[lu].std() / n[tis].std()
        rob[m] = robust(n)
        print(f"  {m}             tissue robust {rob[m]:6.1f} | lung/tissue {rr[m]:.3f}")
    c13 = float(np.corrcoef(noises["M1"][tis], noises["M3"][tis])[0, 1])
    c24 = float(np.corrcoef(noises["M2"][tis], noises["M4"][tis])[0, 1])
    kdir = os.path.join(NM, "dicaugment_kernels")
    fld = P.unit_field_2d(kdir, "standard", (H, W), px, px, 3)
    pida = P.add_pida_zhw(vol, fld, 30.0) - vol
    zc = float(np.corrcoef(pida[0].ravel(), pida[3].ravel())[0, 1])
    ok = {"equal tissue target (max/min < 1.05)": max(rob.values()) / min(rob.values()) < 1.05,
          "map lowers lung noise (M3<M1, M4<M2)": rr["M3"] < rr["M1"] and rr["M4"] < rr["M2"],
          "M4 closer to the simulator than M2": abs(rr["M4"] - r_sim) < abs(rr["M2"] - r_sim),
          "common field (corr M1-M3, M2-M4 > 0.5)": c13 > 0.5 and c24 > 0.5,
          "PIDA z-correlation = 1": abs(zc - 1) < 1e-6}
    print(f"  corr(M1, M3) {c13:.3f} | corr(M2, M4) {c24:.3f} | PIDA corr z(0,3) {zc:.4f}")
    for k, v in ok.items():
        print(f"  {'OK    ' if v else 'FAILED'} {k}")
    print("TEST " + ("OK" if all(ok.values()) else "FAILED"))
    return all(ok.values())


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
