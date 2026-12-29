#!/usr/bin/env python3
"""Run the low-dose noise simulator on CT volumes (.mhd, .nii/.nii.gz or a DICOM series folder).

For every input and every dose fraction / realisation it writes a noisy volume with the same geometry
(and the same format for .mhd inputs) plus a calibration JSON (I0 per slice, measured noise, timings).

Examples:
  python run_simulator.py --input /path/C002/full_dose --out /path/out --doses 0.1
  python run_simulator.py --list scans.txt --out /path/out --doses 0.5 0.25 0.1 --realizations 1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from noise_simulator import NoiseSimulator, merge_config, stable_seed

try:
    import SimpleITK as sitk
except ImportError:  # pragma: no cover
    sitk = None


def read_volume(path):
    if sitk is None:
        sys.exit("SimpleITK is missing: run  pip install SimpleITK")
    if os.path.isdir(path):
        r = sitk.ImageSeriesReader()
        ids = r.GetGDCMSeriesIDs(path)
        if not ids:
            raise FileNotFoundError(f"no DICOM series in {path}")
        r.SetFileNames(r.GetGDCMSeriesFileNames(path, ids[0]))
        img = r.Execute()
    else:
        img = sitk.ReadImage(path)
    return img, sitk.GetArrayFromImage(img).astype(np.float32)  # (Z,Y,X) in HU (rescale applied by ITK)


def base_name(path):
    p = path.rstrip("/\\")
    name = os.path.basename(p)
    for ext in (".nii.gz", ".nii", ".mhd", ".mha"):
        if name.endswith(ext):
            return name[: -len(ext)], ext
    parent = os.path.basename(os.path.dirname(p))
    return f"{parent}_{name}" if parent else name, ".nii.gz"


def write_volume(arr, ref, path):
    out = sitk.GetImageFromArray(np.clip(np.rint(arr), -32768, 32767).astype(np.int16))
    out.CopyInformation(ref)
    sitk.WriteImage(out, path, useCompression=path.endswith(".gz"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="one volume file or DICOM folder")
    g.add_argument("--list", help="text file with one input path per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--doses", type=float, nargs="+", default=[0.5, 0.25, 0.1], help="dose fractions (0-1)")
    ap.add_argument("--realizations", type=int, default=1, help="noise realisations per dose")
    ap.add_argument("--config", help="JSON with overrides of DEFAULT_CONFIG")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--format", choices=["same", "nii"], default="same", help="output format")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cfg = merge_config(json.load(open(a.config)) if a.config else None)
    paths = [a.input] if a.input else [l.strip() for l in open(a.list) if l.strip() and not l.startswith("#")]
    os.makedirs(a.out, exist_ok=True)
    t_init = time.time()
    sim = NoiseSimulator(cfg, device=a.device)
    print(f"Simulator ready on {a.device} (FBP scale factor {sim.fb.scale:.4f}, {time.time() - t_init:.1f} s)")

    for n_in, path in enumerate(paths, 1):
        name, ext = base_name(path)
        ext = ".nii.gz" if a.format == "nii" else ext
        todo = [(f, r) for f in a.doses for r in range(a.realizations)
                if a.overwrite or not os.path.exists(os.path.join(a.out, f"{name}_d{f:g}_r{r}{ext}"))]
        if not todo:
            print(f"[{n_in}/{len(paths)}] {name}: already done")
            continue
        t0 = time.time()
        ref, vol = read_volume(path)
        sx, sy, sz = ref.GetSpacing()
        Z, H, W = vol.shape
        print(f"[{n_in}/{len(paths)}] {name}: {Z}x{H}x{W}, spacing {sx:.3f}x{sy:.3f}x{sz:.3f} mm")
        sinos, calib = sim.project_volume(vol, sx, sy)
        t_proj = time.time() - t0
        med = np.nanmedian(calib["sigma_measured_hu"])
        print(f"    existing noise (median over slices): {med:.1f} HU | I0 median {np.median(calib['I0']):.3g}"
              f" | filter {calib['filter']['chosen']}"
              f" | projection {t_proj:.0f} s")
        timings = {}
        for f, r in todo:
            t1 = time.time()
            seed = stable_seed(name, f, r)
            noisy = sim.add_noise(vol, sinos, calib["I0"], f, sx, sy, seed)
            outp = os.path.join(a.out, f"{name}_d{f:g}_r{r}{ext}")
            write_volume(noisy, ref, outp)
            timings[f"d{f:g}_r{r}"] = round(time.time() - t1, 1)
            print(f"    dose {f:g} realisation {r}: {outp} ({timings[f'd{f:g}_r{r}']} s)")
        info = {
            "input": path, "shape_zyx": [Z, H, W], "spacing_xyz_mm": [sx, sy, sz],
            "doses": a.doses, "realisations": a.realizations, "config": cfg, "fbp_scale": sim.fb.scale,
            "seconds_projection": round(t_proj, 1), "seconds_per_condition": timings,
            "seconds_per_slice_projection": round(t_proj / Z, 4),
            "simulator_version": calib["version"], "filter": calib["filter"],
            **{k: [None if not np.isfinite(x) else float(x) for x in v] for k, v in calib.items()
               if k not in ("version", "filter")},
        }
        with open(os.path.join(a.out, f"{name}_calibration.json"), "w") as fh:
            json.dump(info, fh, indent=1)
        del sinos
        torch.cuda.empty_cache()
    print(f"Total {(time.time() - t_init) / 60:.1f} min")


if __name__ == "__main__":
    main()
