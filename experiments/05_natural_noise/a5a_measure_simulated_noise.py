#!/usr/bin/env python3
"""A5a: the MEASURED noise of the simulated scans (not the nominal sigma/sqrt(f)) + the reproducibility test (E6).

With electronic noise, the noise added by the simulator is larger than the nominal sigma_nat/sqrt(f), so natural and
simulated noise must be compared on the same scale. For each of the 888 scans: regenerate the 50/25/10 % doses with
EXACTLY the configuration and seed of step 4 (stable(uid, "pas3", f)); measure the noise with the SAME estimator as
the natural noise (MAD of the high-pass image in soft tissue, per slice, median per scan); keep only the numbers.
Optional --repro N: the first N scans are generated twice and compared by MD5 (GPU operations can be
non-deterministic). Resumable. Writes <results/step5>/noise_simulated_measured.json.

  python a5a_measure_simulated_noise.py --repro 3      # GPU, 888 scans, a few hours
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.join(HERE, "..", "03_luna16_detection")
sys.path.insert(0, P3)
from common import PROJECT, CONFIG_NOISE, ORIG, SIM_DIR, stable  # noqa: E402

sys.path.insert(0, SIM_DIR)
from noise_simulator import (SIMULATOR_VERSION, NoiseSimulator, highpass, merge_config, robust_sigma,  # noqa: E402
                              smooth_tissue_mask)

DOSES = [0.5, 0.25, 0.1]


def measure(sim, vol):
    """Per-slice noise with the simulator's estimator (same as for the natural noise). Returns the median (HU)."""
    import torch
    cal = sim.cfg["calibration"]
    bs = int(sim.cfg["slice_batch"])
    out = []
    for z0 in range(0, vol.shape[0], bs):
        hu = torch.from_numpy(np.ascontiguousarray(vol[z0: z0 + bs], dtype=np.float32)).to(sim.device)
        mask = smooth_tissue_mask(hu, cal)
        out.append(robust_sigma(highpass(hu, cal["blur_sigma_px"]), mask, cal["min_pixels"]))
    s = np.concatenate(out)
    return float(np.nanmedian(s)), int(np.isfinite(s).sum())


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-list", default=f"{PROJECT}/results/step4/selections/all_888.json")
    ap.add_argument("--out", default=f"{PROJECT}/results/step5")
    ap.add_argument("--repro", type=int, default=3, help="how many scans are generated twice (MD5)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import SimpleITK as sitk
    import torch
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "noise_simulated_measured.json")
    R = json.load(open(path)) if os.path.exists(path) else {"_meta": {}, "scans": {}}
    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    R["_meta"] = {"simulator": SIMULATOR_VERSION, "seed": "stable(uid, 'pas3', f), as in step 4", "doses": DOSES,
                  "estimator": "median over slices of 1.4826*MAD(high-pass) in soft tissue, as for the natural sigma"}
    scans = [s["uid"] for s in json.load(open(a.scan_list))["scans"]]
    t_all = time.time()
    repro = R.get("reproducibility", [])
    for n, uid in enumerate(scans, 1):
        need_repro = len(repro) < a.repro
        if uid in R["scans"] and not need_repro:
            continue
        t0 = time.time()
        ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
        vol = sitk.GetArrayFromImage(ref).astype(np.float32)
        sx, sy, _ = ref.GetSpacing()
        sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
        rec = {"sigma_original": measure(sim, vol)[0],
               "sigma_calibration_median": float(np.nanmedian(calib["sigma_measured_hu"]))}
        for f in DOSES:
            noisy = sim.add_noise(vol, sinos, calib["I0"], f, sx, sy, stable(uid, "pas3", f))
            s, nsl = measure(sim, noisy)
            rec[f"sigma_d{f:g}"] = s
            rec[f"sigma_nominal_d{f:g}"] = rec["sigma_calibration_median"] / np.sqrt(f)
            rec[f"md5_d{f:g}"] = md5(noisy)
            if need_repro and f == 0.1:
                again = sim.add_noise(vol, sinos, calib["I0"], f, sx, sy, stable(uid, "pas3", f))
                repro.append({"uid": uid, "dose": f, "md5_1": rec[f"md5_d{f:g}"], "md5_2": md5(again),
                              "identical": md5(again) == rec[f"md5_d{f:g}"],
                              "diff_max_hu": float(np.abs(again - noisy).max())})
                del again
            del noisy
        rec["n_slices_measured"] = nsl
        R["scans"][uid] = rec
        R["reproducibility"] = repro
        del sinos, vol
        torch.cuda.empty_cache()
        print(f"[{n}/{len(scans)}] {uid[-12:]}: sigma orig {rec['sigma_original']:.1f} HU | 10 %: measured "
              f"{rec['sigma_d0.1']:.1f} vs nominal {rec['sigma_nominal_d0.1']:.1f} | {time.time() - t0:.0f} s", flush=True)
        if n % 10 == 0:
            json.dump(R, open(path, "w"), indent=1)
    S = R["scans"]
    for f in DOSES:
        ratio = [v[f"sigma_d{f:g}"] / v[f"sigma_nominal_d{f:g}"] for v in S.values()
                 if np.isfinite(v[f"sigma_d{f:g}"]) and v[f"sigma_nominal_d{f:g}"] > 0]
        R["_meta"][f"ratio_measured_nominal_d{f:g}"] = {"median": float(np.median(ratio)),
                                                       "p10_p90": [float(np.percentile(ratio, 10)),
                                                                   float(np.percentile(ratio, 90))]}
    json.dump(R, open(path, "w"), indent=1)
    print(f"\n{len(S)} scans measured in {(time.time() - t_all) / 3600:.1f} h -> {path}")
    for f in DOSES:
        m = R["_meta"][f"ratio_measured_nominal_d{f:g}"]
        print(f"  dose {f:g}: measured / nominal noise = {m['median']:.3f} (p10-p90 {m['p10_p90'][0]:.3f}-{m['p10_p90'][1]:.3f})")
    for r in repro:
        print(f"  reproducibility {r['uid'][-12:]} at {r['dose']:g}: {'IDENTICAL' if r['identical'] else 'DIFFERENT'}"
              f" (max diff {r['diff_max_hu']:.3g} HU)")


if __name__ == "__main__":
    main()
