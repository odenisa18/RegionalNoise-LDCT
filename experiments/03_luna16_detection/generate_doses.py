#!/usr/bin/env python3
"""Makes the reduced-dose scans and prepares them for the detector, with EXACTLY the chain of the v4 evaluation.

Per scan: read the original CT (native grid, .mhd); the simulator (Mayo-calibrated configuration) adds the noise for
each requested dose on the native grid, BEFORE resampling, as on a real scanner (dose 1.0 = "original": nothing is
added, same chain as a control); write <out>/<conditie>/nativ/*.mhd. Then each condition is resampled with the MONAI
tutorial script (luna16_prepare_images.py, same configuration as v4: RAS, 0.703 x 0.703 x 1.25 mm) into
<out>/<conditie>/resampled/<uid>/<uid>.nii.gz.
Check: the "original" volumes must be identical to those of the v4 evaluation (monai_det/resampled); the maximum
difference is printed at the end. The noise is reproducible (seed from UID and dose). Native noisy volumes are
deleted after resampling (--pastreaza-nativ keeps them).

  python generate_doses.py --selectie selectie_50.json --doze 1.0 0.1      # GPU
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

from common import CFG, CONFIG_ZGOMOT, ORIG, OUT, RESAMPLED_V4, SIM_DIR, T, cond_name, load_selection, stable

sys.path.insert(0, SIM_DIR)
from noise_simulator import SIMULATOR_VERSION, NoiseSimulator, merge_config  # noqa: E402

try:
    import SimpleITK as sitk
except ImportError:
    sys.exit("SimpleITK is missing: pip install SimpleITK")


def write_like(arr, ref, path):
    out = sitk.GetImageFromArray(np.clip(np.rint(arr), -32768, 32767).astype(np.int16))
    out.CopyInformation(ref)
    sitk.WriteImage(out, path, useCompression=False)  # .mhd + .raw, as the originals


def simulate(a, scans, doses, cfg):
    import torch
    sim = NoiseSimulator(cfg, device=a.device)
    print(f"Simulator {SIMULATOR_VERSION} | filter {cfg['filter']['name']}, bowtie {cfg['bowtie_strength']}, "
          f"tcm {cfg.get('tcm_strength', 0)}, electronic noise {cfg.get('electronic_noise_var', 0):g}", flush=True)
    log = {}
    for i, s in enumerate(scans, 1):
        uid = s["uid"]
        src = os.path.join(ORIG, uid + ".mhd")
        todo = [f for f in doses if not os.path.exists(os.path.join(a.out, cond_name(f), "nativ", uid + ".mhd"))
                and not os.path.exists(os.path.join(a.out, cond_name(f), "resampled", uid, uid + ".nii.gz"))]
        if not todo:
            continue
        if not os.path.exists(src):
            print(f"[{i}/{len(scans)}] {uid}: original MISSING (run download_luna16.py)", flush=True)
            continue
        t0 = time.time()
        for f in todo:
            os.makedirs(os.path.join(a.out, cond_name(f), "nativ"), exist_ok=True)
        if all(f >= 1.0 for f in todo):  # original only: links, no copy
            for ext in (".mhd", ".raw"):
                os.symlink(os.path.join(ORIG, uid + ext), os.path.join(a.out, "original", "nativ", uid + ext))
            continue
        ref = sitk.ReadImage(src)
        vol = sitk.GetArrayFromImage(ref).astype(np.float32)
        sx, sy, _ = ref.GetSpacing()
        sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
        info = {"I0_median": float(np.median(calib["I0"])),
                "sigma_measured_median_hu": float(np.nanmedian(calib["sigma_measured_hu"])),
                "filter": calib["filter"].get("chosen"), "shape": list(vol.shape), "spacing": list(ref.GetSpacing())}
        for f in todo:
            dst = os.path.join(a.out, cond_name(f), "nativ", uid + ".mhd")
            if f >= 1.0:
                for ext in (".mhd", ".raw"):
                    os.symlink(os.path.join(ORIG, uid + ext), dst[:-4] + ext)
                continue
            noisy = sim.add_noise(vol, sinos, calib["I0"], f, sx, sy, stable(uid, "pas3", f))
            write_like(noisy, ref, dst)
            info[f"expected_added_sigma_soft_tissue_hu_d{f:g}"] = float(np.nanmedian(
                calib["sigma_measured_hu"]) * np.sqrt(1.0 / f - 1.0))
            del noisy
        log[uid] = info
        del sinos, vol
        torch.cuda.empty_cache()
        print(f"[{i}/{len(scans)}] {uid[-12:]}: {info['shape'][0]} slices, existing noise "
              f"{info['sigma_measured_median_hu']:.1f} HU, I0 {info['I0_median']:.3g} | {time.time() - t0:.0f} s",
              flush=True)
    path = os.path.join(a.out, "simulare_info.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(log)
    json.dump({**old, "_version": SIMULATOR_VERSION}, open(path, "w"), indent=1)


def resample(a, scans, f):
    """Resampling with luna16_prepare_images.py (MONAI tutorial), as for v4."""
    c = os.path.join(a.out, cond_name(f))
    nat, res = os.path.join(c, "nativ"), os.path.join(c, "resampled")
    os.makedirs(res, exist_ok=True)
    todo = [s["uid"] for s in scans if os.path.exists(os.path.join(nat, s["uid"] + ".mhd"))
            and not os.path.exists(os.path.join(res, s["uid"], s["uid"] + ".nii.gz"))]
    if not todo:
        return
    lst = os.path.join(c, "lista_reesantionare.json")
    json.dump({"training": [{"box": [], "image": f"{u}.mhd", "label": []} for u in todo], "validation": []},
              open(lst, "w"), indent=1)
    env = os.path.join(c, "environment_prepare.json")
    json.dump({"orig_data_base_dir": nat + "/", "data_base_dir": res + "/", "data_list_file_path": lst},
              open(env, "w"), indent=1)
    print(f"== reesantionare {cond_name(f)}: {len(todo)} volume", flush=True)
    subprocess.run([sys.executable, "luna16_prepare_images.py", "-e", env, "-c", CFG], cwd=T, check=True)
    miss = [u for u in todo if not os.path.exists(os.path.join(res, u, u + ".nii.gz"))]
    if miss:
        sys.exit(f"ERROR: {len(miss)} volumes were not resampled, e.g. {miss[0]}")
    if not a.pastreaza_nativ and f < 1.0:
        for u in todo:
            for ext in (".mhd", ".raw"):
                p = os.path.join(nat, u + ext)
                if os.path.exists(p):
                    os.remove(p)


def check_original(a, scans):
    """Is our reprocessed original = the volume used in the v4 evaluation?"""
    diffs = []
    for s in scans:
        u = s["uid"]
        ours = os.path.join(a.out, "original", "resampled", u, u + ".nii.gz")
        v4 = os.path.join(RESAMPLED_V4, u, u + ".nii.gz")
        if os.path.exists(ours) and os.path.exists(v4):
            x = sitk.GetArrayFromImage(sitk.ReadImage(ours)).astype(np.float32)
            y = sitk.GetArrayFromImage(sitk.ReadImage(v4)).astype(np.float32)
            diffs.append(float(np.abs(x - y).max()) if x.shape == y.shape else float("inf"))
    if diffs:
        print(f"CHECK original vs the v4 evaluation volumes: {len(diffs)} scans, maximum difference "
              f"{max(diffs):.3g} HU ({'IDENTICAL' if max(diffs) < 1.0 else 'DIFFERENT - check'})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selectie", required=True)
    ap.add_argument("--doze", type=float, nargs="+", default=[1.0, 0.1])
    ap.add_argument("--config", default=CONFIG_ZGOMOT, help="Mayo-calibrated simulator configuration")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pastreaza-nativ", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.config):
        sys.exit(f"calibrated configuration missing: {a.config}")
    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    scans = load_selection(a.selectie)
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(a.config, os.path.join(a.out, "config_simulator_folosit.json"))
    t0 = time.time()
    simulate(a, scans, a.doze, merge_config(cfg))
    for f in a.doze:
        resample(a, scans, f)
    if 1.0 in a.doze:
        check_original(a, scans)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
