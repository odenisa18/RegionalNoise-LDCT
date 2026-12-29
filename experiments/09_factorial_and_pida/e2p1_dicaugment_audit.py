#!/usr/bin/env python3
"""E2P.1: audit of the PIDA implementation of DICaugment (NPSNoise). CPU only, no data, ~2-5 min.

Run in a SEPARATE environment with the package installed (not the MONAI one):
    python3 -m venv ~/venv_dicaug && ~/venv_dicaug/bin/pip install dicaugment==1.0.7 "setuptools<81"
    ~/venv_dicaug/bin/python e2p1_dicaugment_audit.py
Checks:
  1. our copy (pida_dicaugment.py) gives EXACTLY the package result (same seed), for all kernels;
  2. test tensor 49 x 49 x 17 (H, W, D): z-correlation at lags 1-8 (expected 1: the same 2-D field repeated);
  3. magnitude 1, 2, 5, 10, 20, 40: realised SD after astype(int16) vs magnitude (truncation towards zero loses a lot
     at small magnitude), fraction of zeros, mean;
  4. on a 512 x 512 grid (0.7 mm): f_mean / f_med of each kernel's NPS (the texture imposed by PIDA);
  5. usage pitfalls: integer magnitude (assert on magnitude[0] -> error), axis order (H, W, D).
Output: e2p1_audit_dicaugment.json next to the script (and on screen).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "noise_models"))
import pida_dicaugment as P  # noqa: E402


def kdir_of_package():
    import dicaugment
    return os.path.join(os.path.dirname(dicaugment.__file__), "augmentations", "dicom", "data", "kernels")


def zcorr(vol_hwd, lag):
    a, b = vol_hwd[..., :-lag].astype(float).ravel(), vol_hwd[..., lag:].astype(float).ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def radial_freqs(field, px):
    H, W = field.shape
    ps = np.abs(np.fft.fft2(field)) ** 2
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(W, d=px), np.fft.fftfreq(H, d=px)))
    w = ps.ravel() / ps.sum()
    fs = f.ravel()
    o = np.argsort(fs)
    cdf = np.cumsum(w[o])
    return float((w * fs).sum()), float(fs[o][np.searchsorted(cdf, 0.5)])


def main():
    import dicaugment as dca
    from dicaugment.augmentations.dicom import functional as Fd
    kdir = kdir_of_package()
    from importlib.metadata import version
    R = {"version_dicaugment": version("dicaugment"),       # dca.__version__ still says 1.0.1 in package 1.0.7
         "version_numpy": np.__version__, "directory_kernels": kdir}
    print(f"DICaugment {R['version_dicaugment']} | kernels: {kdir}")

    # 1. our copy == the installed package
    eq = {}
    for k in P.KERNELS:
        rad = P.load_kernel(kdir, k)
        a = Fd._nps_radial_to_cartesian(rad, (49, 49), 0.7, 0.7)
        b = P.nps_radial_to_cartesian(rad, (49, 49), 0.7, 0.7)
        np.random.seed(123)
        na = Fd._generate_NPS_noise(a)
        nb = P.generate_nps_noise(b, np.random.RandomState(123))
        eq[k] = bool(np.array_equal(a, b) and np.allclose(na, nb, rtol=0, atol=1e-12))
    np.random.seed(5)
    img = np.zeros((49, 49, 17), dtype=np.int16)
    out_pkg = Fd.add_noise_nps(img, kernel="standard", x_step=0.7, y_step=0.7, magnitude=20)
    fld = P.unit_field_2d(kdir, "standard", (49, 49), 0.7, 0.7, 5)
    out_ours = P.add_pida_zhw(np.zeros((17, 49, 49), np.float32), fld, 20)
    eq["volume_complete_standard_m20"] = bool(np.array_equal(out_pkg.transpose(2, 0, 1).astype(np.float32), out_ours))
    R["copy_identical"] = eq
    print(f"1. copy identical to the package: {all(eq.values())} ({sum(eq.values())}/{len(eq)})")

    # 2. z-correlation
    zc = {lag: zcorr(out_pkg, lag) for lag in range(1, 9)}
    R["correlation_z_lag_1_8"] = zc
    same = bool(all(np.array_equal(out_pkg[..., 0], out_pkg[..., j]) for j in range(out_pkg.shape[2])))
    R["same_slice_per_whole_volume"] = same
    print(f"2. z-correlation (lag 1-8): " + ", ".join(f"{v:.3f}" for v in zc.values())
          + f" | all slices identical: {same}")

    # 3. magnitude and int16
    mags = {}
    for m in (1, 2, 5, 10, 20, 40):
        np.random.seed(7)
        o = Fd.add_noise_nps(np.zeros((128, 128, 4), np.int16), "standard", 0.7, 0.7, m)[..., 0].astype(float)
        mags[m] = {"sd_realized": float(o.std()), "ratio_sd_magnitude": float(o.std() / m),
                   "fraction_zero": float(np.mean(o == 0)), "mean": float(o.mean())}
        print(f"3. magnitude {m:2d}: realised SD {o.std():6.2f} ({100 * o.std() / m:5.1f} %), zeros "
              f"{100 * np.mean(o == 0):4.1f} %, mean {o.mean():+.3f}")
    R["magnitude_int16"] = mags

    # 4. texture imposed by each kernel
    tex = {}
    for k in P.KERNELS:
        f2 = P.unit_field_2d(kdir, k, (512, 512), 0.7, 0.7, 1)
        fm, fmed = radial_freqs(f2, 0.7)
        tex[k] = {"f_mean_per_mm": fm, "f_med_per_mm": fmed}
    R["texture_kernels_512_0p7mm"] = tex
    print("4. f_mean (1/mm), 512 x 512, 0,7 mm: " + ", ".join(f"{k} {v['f_mean_per_mm']:.3f}" for k, v in tex.items()))

    # 5. pitfalls
    try:
        dca.NPSNoise(magnitude=20)
        R["magnitude_int_accepted"] = True
    except Exception as e:  # noqa: BLE001
        R["magnitude_int_accepted"] = f"NO: {type(e).__name__}: {e}"
    print(f"5. NPSNoise(magnitude=20) (int): {R['magnitude_int_accepted']}")
    R["order_axes"] = "(H, W, D): depth is the last axis; a (Z, H, W) volume passed directly would get the 2-D field in the (Z, H) plane"
    json.dump(R, open(os.path.join(HERE, "e2p1_audit_dicaugment.json"), "w"), indent=1)
    ok = all(eq.values())
    print(f"\nE2P.1 {'OK' if ok else 'THE COPY DIFFERS FROM THE PACKAGE -> check the log'} -> e2p1_audit_dicaugment.json")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
