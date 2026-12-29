#!/usr/bin/env python3
"""E-C1, Mayo part: regional noise along the processing chain, 40 test patients. GPU (generation) + CPU, ~1 h.

Written 29 Dec 2026, before the run (answer to the review of 29 Dec 2026: section 3, P0.1; section 6). Descriptive audit, no detector.
Stages G / F / Q / R / D and the indicators: see ec1_common.py. Nothing of R5 / E2P.2 is changed: the same 40 test
patients, 48 central slices, seeds, masks and gains (the noise comes from r9_mayo_floor.base_noises, which repeats
the R5 / E2P.2 generation). No amplitude is refitted (review, section 3.5: one factor at a time).

Images (all residuals against the original Mayo acquisition, REF100, after the same stage):
  REF10         Mayo projection-noise-insertion image at 10 % of the original exposure (int16 DICOM; G = F = Q)
  M5            our simulator: G without the floor, F with it (= Table 3)
  M1..M4        the R5 order (= Table 3): G = gain x noise without the floor, F = gain x (floored image - original)
  M1_LO..M4_LO  the LUNA16 order: the same G, then the floor applied to the image after the gain
  PIDA_global   E2P.2 PIDA_global (no floor: G = F)
The gains are the R5 / E2P.2 ones (read from their summaries). Errors are against REF10 at the same stage.

Stop checks: (1) at F, for every patient, the tissue and lung errors of M5, M1..M4 and PIDA_global match
r5_patients.csv / e2p2_patients.csv within 0.01 pp (the generation is the one of Table 3); (2) the in-process
resampling equals luna16_prepare_images.py run as a subprocess on the first patient (<= 0.001 HU; skipped with
--without-script); (3) the NPS integral equals the mean ROI variance (Parseval), relative 1e-6.
Output: 02_mayo_validation/results_mayo/ec1_chain/{ec1_mayo_patients.json, ec1_mayo_summary.json}

  cd ~/project/09_factorial_and_pida
  python ec1_chain_mayo.py --mayo ~/project/data/mayo_chest --limit 2   # trial (~5 min)
  python ec1_chain_mayo.py --mayo ~/project/data/mayo_chest             # all 40 (~1 h)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

import ec1_common as E
from revision_common import CFG, CONFIG_NOISE, P2, T
from image_domain_models import MODELS
import r9_mayo_floor as R9

sys.path.insert(0, P2)
from compare_with_mayo import load_patients, masks, merge_config, split_patients  # noqa: E402
from noise_simulator import NoiseSimulator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ("REF10", "M5") + MODELS + tuple(f"{m}_LO" for m in MODELS) + ("PIDA_global",)
CHECKED = {"M5": ("r5", "M5"), **{m: ("r5", m) for m in MODELS}, "PIDA_global": ("e2", "PIDA_global")}
TOL_PP = 0.01


def sitk_ref(shape_zhw, sp):
    import SimpleITK as sitk
    img = sitk.Image(int(shape_zhw[2]), int(shape_zhw[1]), int(shape_zhw[0]), sitk.sitkInt16)
    img.SetSpacing(tuple(float(s) for s in sp))
    return img


def script_check(chain, path, ours, work):
    """Check 2: run luna16_prepare_images.py itself on one stored volume and compare with the in-process result."""
    import SimpleITK as sitk
    nat, res = os.path.join(work, "script_nat"), os.path.join(work, "script_res")
    os.makedirs(nat, exist_ok=True)
    os.makedirs(res, exist_ok=True)
    name = os.path.basename(path)[:-4]
    for ext in (".mhd", ".raw"):
        shutil.copy(path[:-4] + ext, os.path.join(nat, name + ext))
    lst = os.path.join(work, "script_list.json")
    json.dump({"training": [{"box": [], "image": name + ".mhd", "label": []}], "validation": []}, open(lst, "w"))
    env = os.path.join(work, "script_env.json")
    json.dump({"orig_data_base_dir": nat + "/", "data_base_dir": res + "/", "data_list_file_path": lst}, open(env, "w"))
    subprocess.run([sys.executable, "luna16_prepare_images.py", "-e", env, "-c", CFG], cwd=T, check=True,
                   stdout=subprocess.DEVNULL)
    y = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(res, name, name + ".nii.gz"))).astype(np.float32)
    return E.match_reference(ours, y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", required=True)
    ap.add_argument("--config", default=CONFIG_NOISE)
    ap.add_argument("--kernels", default=os.path.join(HERE, "..", "..", "noise_models", "dicaugment_kernels"))
    ap.add_argument("--results", default=os.path.join(P2, "results_mayo"))
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--without-script", action="store_true", help="skip check 2 (trial runs only)")
    a = ap.parse_args()
    import SimpleITK as sitk
    out = os.path.join(a.results, "ec1_chain")
    os.makedirs(out, exist_ok=True)
    r5 = json.load(open(os.path.join(a.results, "r5_m1_m4", "r5_summary.json")))
    e2 = json.load(open(os.path.join(a.results, "e2p2_pida", "e2p2_summary.json")))
    gain, g_pida = r5["gain_tissue"], e2["gain_PIDA_global"]
    ref = {"r5": R9.read_csv(os.path.join(a.results, "r5_m1_m4", "r5_patients.csv")),
           "e2": R9.read_csv(os.path.join(a.results, "e2p2_pida", "e2p2_patients.csv"))}
    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    cal = sim.cfg["calibration"]
    _, _, valid_ids = split_patients(a.mayo)
    if a.limit:
        valid_ids = valid_ids[: a.limit]
    pp = os.path.join(out, "ec1_mayo_patients.json")
    done = json.load(open(pp)) if os.path.exists(pp) else {}
    chain = E.Chain(os.path.join(out, "tmp"))
    print(f"gains read: M1-M4 {gain}, PIDA_global {g_pida:.4f}; {len(MODELS)} images per patient; resampling to "
          f"{chain.spacing} mm{' (SMOKE TEST: scipy, not MONAI)' if E.SMOKE else ''}", flush=True)
    t0 = time.time()
    script_done = a.without_script or E.SMOKE
    worst = {"pp": 0.0, "parseval": 0.0, "script": None}
    for i, pid in enumerate(valid_ids, 1):
        if pid in done:
            continue
        pts = load_patients(a, [pid])
        if not pts:
            continue
        p = pts[0]
        b, _ = R9.base_noises(p, sim, a.kernels)
        full = p.full
        GF = {"REF10": (p.D_mayo, p.D_mayo), "M5": (b["M5_nofloor"], b["M5_floor"])}
        for m in MODELS:
            G = gain[m] * b[f"{m}_nofloor"]
            GF[m] = (G, gain[m] * b[f"{m}_floor"])
            GF[f"{m}_LO"] = (G, sim._finish(full, G) - full)
        GF["PIDA_global"] = (g_pida * b["PIDA_global"], g_pida * b["PIDA_global"])
        del b
        Z = full.shape[0]
        zall = np.arange(Z)
        rec = {m: {} for m in MODELS}
        cache_n, cache_r = {}, {}
        # ---- native grid: G, F, Q (regions and NPS corners of Table 3)
        for m in MODELS:
            G, F = GF[m]
            Qimg = np.clip(np.rint(full + F), -32768, 32767)
            for st, res, deg in (("G", G, full + G), ("F", F, full + F), ("Q", Qimg - full, Qimg)):
                ex = E.clip_extras(st, G=G, F=F, orig=full)
                rec[m][st] = E.stage_record(st, res, deg, full, p.mk, zall, cal, sim.device, p.corners, p.sp[0],
                                            p.sp[1], cache_n, extra=ex, curve=True)
        # check 1 (Table 3), at F
        bad = []
        for m, (src, col) in CHECKED.items():
            for key, reg in (("sigma_err_pct", "tissue"), ("sigma_lung_err_pct", "lung")):
                e = E.err_pct(rec[m]["F"][reg]["sd"], rec["REF10"]["F"][reg]["sd"])
                d = e - float(ref[src][pid][f"{col}.{key}"])
                worst["pp"] = max(worst["pp"], abs(d))
                if abs(d) > TOL_PP:
                    bad.append((m, key, round(d, 4)))
        if bad:
            chain.cleanup()
            E.stop(f"{pid}: the generation does not reproduce Table 3 (R5 / E2P.2): {bad}")
        # ---- R and D: every image through the same chain
        sref = sitk_ref(full.shape, p.sp)
        po = chain.write(f"{pid}__orig", full, sref, sitk)
        Ro = chain.resample(po)
        if not script_done:
            d, fl = script_check(chain, po, Ro, os.path.join(out, "tmp"))
            worst["script"] = d
            print(f"  check 2: in-process resampling vs luna16_prepare_images.py: max {d:.2e} HU (flip {fl})",
                  flush=True)
            if d > 1e-3:
                chain.cleanup()
                E.stop("the in-process resampling differs from luna16_prepare_images.py")
            script_done = True
        chain.remove(po)
        Do = E.detector_input(Ro)
        mk_r = masks(Ro)
        zr = np.arange(Ro.shape[0])
        cr = E.corners_for(mk_r[3], zr, max_rois=4000)
        sp_r = chain.spacing
        for m in MODELS:
            G, F = GF[m]
            pm = chain.write(f"{pid}__{m}", full + F, sref, sitk)
            Rm = chain.resample(pm)
            chain.remove(pm)
            Dm = E.detector_input(Rm)
            resR, resD = Rm - Ro, Dm - Do
            rec[m]["R"] = E.stage_record("R", resR, Rm, Ro, mk_r, zr, cal, sim.device, cr, sp_r[0], sp_r[1], cache_r,
                                         curve=True)
            ex = E.clip_extras("D", orig=Ro, deg=Rm)
            rec[m]["D"] = E.stage_record("D", resD, Dm, Do, mk_r, zr, cal, sim.device, cr, sp_r[0], sp_r[1], cache_r,
                                         extra=ex, curve=True)
            del Rm, Dm, resR, resD
        for m in MODELS:
            for st in E.STAGES:
                n = rec[m][st].get("nps")
                if n and n["roi_variance"] > 0:
                    worst["parseval"] = max(worst["parseval"], abs(n["nps_variance"] / n["roi_variance"] - 1.0))
        if worst["parseval"] > 1e-6:
            chain.cleanup()
            E.stop(f"NPS integral differs from the ROI variance by {worst['parseval']:.2e}")
        done[pid] = {"kernel": p.tags.get("kernel"), "slice_mm": float(p.sp[2]), "px_mm": float(p.sp[0]),
                     "n_slices_native": int(Z), "n_slices_resampled": int(Ro.shape[0]), "images": rec}
        json.dump(E.jsonable(done), open(pp, "w"))
        g = lambda m, st: rec[m][st]["rnr"]  # noqa: E731
        print(f"  [{i}/{len(valid_ids)}] {pid}: RNR G/F/R/D  REF10 {g('REF10', 'G'):.2f}/{g('REF10', 'F'):.2f}/"
              f"{g('REF10', 'R'):.2f}/{g('REF10', 'D'):.2f} | M5 {g('M5', 'G'):.2f}/{g('M5', 'F'):.2f}/"
              f"{g('M5', 'R'):.2f}/{g('M5', 'D'):.2f} | M2 {g('M2', 'G'):.2f}/{g('M2', 'F'):.2f}/{g('M2', 'R'):.2f}/"
              f"{g('M2', 'D'):.2f} | PIDA {g('PIDA_global', 'G'):.2f}/{g('PIDA_global', 'D'):.2f} | check OK | "
              f"{time.time() - t0:.0f} s", flush=True)
        del GF, Ro, Do, mk_r, p, pts
    chain.cleanup()

    recs = [v["images"] for k, v in done.items() if k in valid_ids]
    S = {"n_patients": len(recs), "stages": E.STAGE_NAME, "models": list(MODELS), "reference": "REF10",
         "gains": {"M1-M4": gain, "PIDA_global": g_pida}, "resampling_mm": chain.spacing,
         "checks": {"table3_max_abs_diff_pp": worst["pp"], "parseval_max_rel": worst["parseval"],
                    "script_vs_inprocess_max_hu": worst["script"]},
         "summary": E.summarize(recs, MODELS, "REF10")}
    json.dump(E.jsonable(S), open(os.path.join(out, "ec1_mayo_summary.json"), "w"), indent=1)
    E.print_rnr_table(S["summary"], MODELS, "REF10",
                      f"Mayo, {len(recs)} test patients: RNR (median) and lung SD error vs REF10 at each stage")
    print(f"\nchecks: Table 3 max {worst['pp']:.4f} pp (tolerance {TOL_PP}); Parseval {worst['parseval']:.1e}; "
          f"script vs in-process {worst['script']}")
    print(f"DONE in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
