"""Shared paths and helpers for the factorial design, PIDA and audit analyses (R1-R6, E2P).

New predictions go to $NOISE_STUDY_HOME/project/results/step4/<condition>/ (next to the dose-level
predictions), new tables to .../results/paper1/<analysis>/.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))            # experiments/
P2 = os.path.join(ROOT, "02_mayo_validation")
P3 = os.path.join(ROOT, "03_luna16_detection")
P6 = os.path.join(ROOT, "..", "evaluation")             # noise_measurement.py
P7 = os.path.join(ROOT, "06_nodule_level")
P9 = os.path.join(ROOT, "07_control_experiments")
NOISE_MODELS = os.path.join(ROOT, "..", "noise_models")
for _p in (P3, P7, NOISE_MODELS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import PROJECT, CFG, CONFIG_NOISE, ORIG, SIM_DIR, T, stable  # noqa: E402,F401
from nodule_common import fast_cpm, fr, load_annotations, load_scans, load_thresholds, thr_for  # noqa: E402,F401

STEP4 = f"{PROJECT}/results/step4"
STEP5 = f"{PROJECT}/results/step5"
OUT1 = f"{PROJECT}/results/paper1"
F10 = 0.1
# LUNA16: 888 scans of 887 patients; only LIDC-IDRI-0332 has two scans (subsets 2 and 6)
P0332 = ["1.3.6.1.4.1.14519.5.2.1.6279.6001.316900421002460665752357657094",
         "1.3.6.1.4.1.14519.5.2.1.6279.6001.159996104466052855396410079250"]


def run(cmd, cwd=None):
    print("$ " + " ".join(os.path.basename(str(c)) if i == 1 else str(c) for i, c in enumerate(cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)


def patient_clusters(series):
    """Bootstrap unit = patient: the two scans of 0332 are drawn together (887 clusters)."""
    pair = [s for s in P0332 if s in series]
    return [[s] for s in series if s not in P0332] + ([pair] if pair else [])


def load_per(conds, series, ann, exc, quiet=False):
    """per[c][uid] = (TP scores in annotation order, FP scores), official LUNA16 rules."""
    per = {}
    for c in conds:
        p = os.path.join(STEP4, c, "detection", "result_all.csv")
        if not os.path.exists(p):
            if not quiet:
                print(f"({c} missing: skipped)")
            continue
        cand = fr.read_rows(p, ["coordX", "coordY", "coordZ", "probability"])
        per[c] = {s: fr.per_scan_outcomes(ann.get(s, []), exc.get(s, []), cand.get(s, [])) for s in series}
    return per


def cpm_of(per_c, scans):
    return fast_cpm([x for s in scans for x in per_c[s][0]], [x for s in scans for x in per_c[s][1]], len(scans))


def patient_resamples(scans, n_boot, seed):
    """Bootstrap replicates; each is a list of scans drawn by PATIENT (the same list for all conditions)."""
    cl = patient_clusters(scans)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(cl))
    return [[s for i in rng.choice(idx, len(idx)) for s in cl[i]] for _ in range(n_boot)]


def pct(v, q):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) else float("nan")


def ci(v):
    return [pct(v, 2.5), pct(v, 97.5)]


def write_like(arr, ref, path, sitk):
    """As for the dose levels: the volume is written as int16 with the geometry of the original."""
    out = sitk.GetImageFromArray(np.clip(np.rint(arr), -32768, 32767).astype(np.int16))
    out.CopyInformation(ref)
    sitk.WriteImage(out, path, useCompression=False)


def resample_detect_fold(cond, part, k):
    """native/<uid>.mhd -> MONAI resampling (as for the baseline) -> model of fold k -> result_fold<k>.csv.
    Volumes are deleted after use (only predictions are kept). Same chain as run_experiments.py."""
    py = sys.executable
    c = os.path.join(STEP4, cond)
    nat, res = os.path.join(c, "native"), os.path.join(c, "resampled")
    todo = [s["uid"] for s in part if os.path.exists(os.path.join(nat, s["uid"] + ".mhd"))
            and not os.path.exists(os.path.join(res, s["uid"], s["uid"] + ".nii.gz"))]
    if todo:
        os.makedirs(res, exist_ok=True)
        lst = os.path.join(c, "list_resampling.json")
        json.dump({"training": [{"box": [], "image": f"{u}.mhd", "label": []} for u in todo], "validation": []},
                  open(lst, "w"), indent=1)
        env = os.path.join(c, "environment_prepare.json")
        json.dump({"orig_data_base_dir": nat + "/", "data_base_dir": res + "/", "data_list_file_path": lst},
                  open(env, "w"), indent=1)
        run([py, "luna16_prepare_images.py", "-e", env, "-c", CFG], cwd=T)
        for u in todo:
            for ext in (".mhd", ".raw"):
                if os.path.exists(os.path.join(nat, u + ext)):
                    os.remove(os.path.join(nat, u + ext))
    sel_dir = os.path.join(c, "selections")
    os.makedirs(sel_dir, exist_ok=True)
    sel = os.path.join(sel_dir, f"fold{k}.json")
    json.dump({"scans": part}, open(sel, "w"))
    run([py, os.path.join(P3, "detect.py"), "--selection", sel, "--condition", cond, "--out", STEP4, "--bootstrap", "0"])
    for s in part:
        shutil.rmtree(os.path.join(res, s["uid"]), ignore_errors=True)


def assemble(cond, allscans):
    """result_all.csv = the 10 folds concatenated (all 888 scans)."""
    det = os.path.join(STEP4, cond, "detection")
    miss = [k for k in range(10) if not os.path.exists(os.path.join(det, f"result_fold{k}.csv"))]
    if miss:
        print(f"{cond}: folds {miss} missing; result_all.csv NOT written")
        return False
    with open(os.path.join(det, "result_all.csv"), "w", newline="") as fo:
        for k in range(10):
            lines = open(os.path.join(det, f"result_fold{k}.csv")).readlines()
            fo.writelines(lines if k == 0 else lines[1:])
    open(os.path.join(det, "seriesuids.csv"), "w").write("\n".join(s["uid"] for s in allscans) + "\n")
    return True


def all_scans():
    p = os.path.join(STEP4, "selections", "all_888.json")
    scans = json.load(open(p))["scans"]
    for s in scans:
        s["fold"] = int(s["fold"])
    return scans


def a5a():
    """Noise measured in A5a (original sigma, sigma at 10 %) and the DICOM metadata."""
    mz = json.load(open(os.path.join(STEP5, "noise_simulated_measured.json")))["scans"]
    meta = json.load(open(os.path.join(STEP5, "metadata_dicom.json")))
    return mz, meta


def e2_fraction(uid, mz):
    """Exactly the E2 fraction (frac_for in run_experiments.py, nps/white mode, f = 0.1): the comparator adds
    sigma0 * sqrt(1/f' - 1) = sqrt(sigma10^2 - sigma0^2)  =>  f' = sigma0^2 / sigma10^2."""
    r = mz.get(uid)
    if not r or not np.isfinite(r.get("sigma_d0.1", np.nan)) or not r.get("sigma_original"):
        return F10
    return float(min(0.999, (r["sigma_original"] / r["sigma_d0.1"]) ** 2))
