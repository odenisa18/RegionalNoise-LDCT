#!/usr/bin/env python3
"""E-C1, LUNA16 part: regional noise along the processing chain up to the detector input. GPU + CPU, no detector.

Written 29 Dec 2026, before the run (answer to the review of 29 Dec 2026: section 3, P0.1; section 6). Stages G / F / Q / R / D and the
indicators: see ec1_common.py. The noise of every model is regenerated exactly as for the detection results:
  M1..M4       realization a of R3 (generate_m1_m4, seed stable(uid, "FACT", "a"), the E2 target f' from A5a)
  M5           our simulator at 10 % (= dose_10: seed stable(uid, "pas3", 0.1)); G without the floor, F with it
  PIDA_global  E2P.3 (field seed stable(uid, "PIDA"), tissue-matched magnitude; no floor)
Errors are against M5 at the same stage (M5 is the reference of the detection results).

Scans (fixed now, before any E-C1 number is seen): a stratified subset, the strata of the article (kernel BONE or
not x sigma_d0.1 <= 150 HU or > 150 HU, sigma_d0.1 from A5a, a missing value counts as > 150 as in R4); inside each
stratum the scans are taken in the order of crc32("uid|EC1"): 80 of the 591 other <= 150, both BONE <= 150, 50 of the
218 BONE > 150, 50 of the 77 other > 150 (182 scans). --all takes all 888.
Second BONE example of Fig. 3 (review, section 11.3), fixed now: among the selected BONE scans, the one whose sigma_d0.1
is closest to the median sigma_d0.1 of all BONE scans; slice = the one with the largest lung mask; saved as
ec1_bone_slice.npz (same keys as f6_slice.npz, without the Mayo image).

Stop checks, every scan: (1) the noise of M5 and M1..M4 reproduces the R3a audit (region_stats SD before and after
the floor, lung and tissue, relative 1e-3, audit_ceiling_a.json); (2) the PIDA_global magnitude reproduces E2P.3
(generation_info.json, relative 1e-4); (3) our resampled original equals the volume the detector was evaluated on
(RESAMPLED_V4, max 0.5 HU; an axis flip is reported, not a failure); (4) Parseval (NPS integral = mean ROI variance).

Rule fixed now for raising E-C2 to P0 (review, section 3.5 and P1), evaluated by --analysis on the <= 150 HU scans at
the detector input (D): E-C2 becomes P0 if ANY of
  (a) the median lung SD ratio M2 / M5 is below 1.15 (the native excess of M2 over M5 in lung mostly gone);
  (b) the median RNR of M2 is within 10 % of the median RNR of M5;
  (c) M4 is no longer closer to M5 than M2 in lung (median |lung SD error vs M5| of M4 >= that of M2).
Output: results/paper1/ec1_chain/luna/<uid>.json, ec1_luna_summary.json, ec1_bone_slice.npz

  cd ~/project/09_factorial_and_pida
  python ec1_chain_luna16.py --folds 0 --max-scans 2          # trial (~5 min)
  python ec1_chain_luna16.py                                      # 182 scans (~1.5-2 min / scan); resumable
  python ec1_chain_luna16.py --analysis                            # tables + the E-C2 rule (CPU, 1 min)
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

import ec1_common as E
from revision_common import CONFIG_NOISE, F10, ORIG, OUT1, P2, STEP4, a5a, all_scans, e2_fraction, stable
from image_domain_models import MODELS, generate_m1_m4, kernel_bone, region_stats
import pida_dicaugment as P

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ("M5",) + MODELS + ("PIDA_global",)
QUOTA = {("other", "<=150"): 80, ("BONE", "<=150"): None, ("BONE", ">150"): 50, ("other", ">150"): 50}
TOL_REL = 1e-3
TOL_MAG = 1e-4
TOL_V4 = 0.5
ZSTEP = 4          # every 4th slice for the indicators (75 or more slices per scan; ~2x faster than every 2nd)
sys.path.insert(0, P2)


def cell_of(uid, mz, meta):
    s = (mz.get(uid) or {}).get("sigma_d0.1", np.inf)
    hi = not (np.isfinite(s) and s <= 150)
    return ("BONE" if kernel_bone(meta, uid) else "other", ">150" if hi else "<=150")


def select(allscans, mz, meta, all):
    cells = {}
    for s in allscans:
        cells.setdefault(cell_of(s["uid"], mz, meta), []).append(s)
    sel = []
    for c, lst in sorted(cells.items()):
        lst = sorted(lst, key=lambda s: E.crc_order(s["uid"]))
        n = QUOTA.get(c)
        sel += lst if (all or n is None) else lst[:n]
    bone = [(mz.get(s["uid"]) or {}).get("sigma_d0.1", np.nan) for s in allscans if kernel_bone(meta, s["uid"])]
    med = float(np.nanmedian(bone))
    cand = [s for s in sel if kernel_bone(meta, s["uid"]) and np.isfinite((mz.get(s["uid"]) or {}).get("sigma_d0.1",
                                                                                                         np.nan))]
    pick = min(cand, key=lambda s: abs(mz[s["uid"]]["sigma_d0.1"] - med))["uid"] if cand else None
    return sel, {k: len(v) for k, v in cells.items()}, pick, med


def pida_global(vol, sx, sy, uid, meta, mz, sim, kernels):
    """E2P.3, PIDA_global, unchanged (e2p3_pida_luna16.py)."""
    import torch
    from noise_simulator import highpass, robust_sigma, smooth_tissue_mask
    cal = sim.cfg["calibration"]
    Z, H, W = vol.shape
    kname, exact = P.map_kernel((meta.get(uid) or {}).get("kernel"))
    field = P.unit_field_2d(kernels, kname, (H, W), sx, sy, stable(uid, "PIDA"))
    ft = torch.from_numpy(field.astype(np.float32))
    e_u, s_m = [], []
    for z0 in range(0, Z, 32):
        hu = torch.from_numpy(np.ascontiguousarray(vol[z0: z0 + 32]))
        mk = smooth_tissue_mask(hu, cal)
        s_m.append(robust_sigma(highpass(hu, cal["blur_sigma_px"]), mk, cal["min_pixels"]))
        e_u.append(robust_sigma(highpass(ft[None].expand(hu.shape[0], H, W).contiguous(), cal["blur_sigma_px"]),
                                mk, cal["min_pixels"]))
    e_u, s_m = np.concatenate(e_u), np.concatenate(s_m)
    fp = e2_fraction(uid, mz)
    m_g = float(np.nanmedian(s_m * float(cal.get("sigma_correction", 1.0))) * math.sqrt(1.0 / fp - 1.0)
                / np.nanmedian(e_u))
    return P.add_pida_zhw(vol, field, m_g) - vol, m_g, kname, exact


def process(s, a, sim, cpu_sim, mz, meta, aud, pida_info, chain, out_dir, pick):
    import SimpleITK as sitk
    from compare_with_mayo import masks
    from common import RESAMPLED_V4
    cal = sim.cfg["calibration"]
    uid = s["uid"]
    t1 = time.time()
    ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
    vol = sitk.GetArrayFromImage(ref).astype(np.float32)
    sx, sy, _ = ref.GetSpacing()
    fp = e2_fraction(uid, mz)
    sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
    raw, _ = generate_m1_m4(sim, vol, fp, sinos, calib["I0"], sx, sy, stable(uid, "FACT", "a"))
    floor = sim.cfg.get("output_floor_hu")
    sim.cfg["output_floor_hu"] = None
    try:
        raw["M5"] = sim.add_noise(vol, sinos, calib["I0"], F10, sx, sy, stable(uid, "pas3", F10)) - vol
    finally:
        sim.cfg["output_floor_hu"] = floor
    del sinos
    raw["PIDA_global"], m_g, kname, exact = pida_global(vol, sx, sy, uid, meta, mz, cpu_sim, a.kernels)
    tissue, lung, body, body_in = mk = masks(vol)
    # checks 1 and 2
    bad = []
    if uid not in aud:
        bad.append("no R3a audit record")
    else:
        for m in ("M5",) + MODELS:
            for reg, msk in (("lung", lung), ("tissue", tissue)):
                r, r0 = region_stats(raw[m], vol, sim, msk), (aud[uid].get(m) or {}).get(reg)
                if r is None or r0 is None:
                    continue
                for k in ("sd_before", "sd_after"):
                    if abs(r[k] / r0[k] - 1.0) > TOL_REL:
                        bad.append(f"{m} {reg} {k} {r[k]:.3f} vs {r0[k]:.3f}")
    m0 = (pida_info.get(uid) or {}).get("magnitude_hu")
    if m0 is None or abs(m_g / m0 - 1.0) > TOL_MAG:
        bad.append(f"PIDA magnitude {m_g:.4f} vs {m0}")
    if bad:
        return None, f"the generation does not reproduce R3a / E2P.3: {bad}"
    rec = {m: {} for m in MODELS}
    Z = vol.shape[0]
    zsel = np.arange(0, Z, ZSTEP)
    corners = E.corners_for(body_in, zsel)
    cache_n, cache_r = {}, {}
    fig = {}
    zfig = int(np.argmax(lung.reshape(Z, -1).sum(1))) if uid == pick else None
    paths = {}
    for m in MODELS:
        G = raw.pop(m)
        F = G if m == "PIDA_global" else sim._finish(vol, G) - vol
        Qimg = np.clip(np.rint(vol + F), -32768, 32767)
        for st, res, deg in (("G", G, vol + G), ("F", F, vol + F), ("Q", Qimg - vol, Qimg)):
            rec[m][st] = E.stage_record(st, res, deg, vol, mk, zsel, cal, sim.device, corners, sx, sy, cache_n,
                                        extra=E.clip_extras(st, G=G, F=F, orig=vol))
        if zfig is not None:
            fig[m] = (vol + F)[zfig]
        paths[m] = chain.write(f"{uid[-12:]}__{m}", vol + F, ref, sitk)
        del G, F, Qimg
    po = chain.write(f"{uid[-12:]}__orig", vol, ref, sitk)
    Ro = chain.resample(po)
    chain.remove(po)
    v4 = os.path.join(RESAMPLED_V4, uid, uid + ".nii.gz")
    if os.path.exists(v4) and not E.SMOKE:
        dv4, flip = E.match_reference(Ro, sitk.GetArrayFromImage(sitk.ReadImage(v4)).astype(np.float32))
    else:
        dv4, flip = (float("nan"), None)
    if not E.SMOKE and not (dv4 <= TOL_V4):
        for p_ in paths.values():
            chain.remove(p_)
        return None, f"our resampled original differs from the evaluated volume: {dv4} HU ({v4})"
    Do = E.detector_input(Ro)
    mk_r = masks(Ro)
    zr = np.arange(0, Ro.shape[0], ZSTEP)
    cr = E.corners_for(mk_r[3], zr)
    spr = chain.spacing
    for m in MODELS:
        Rm = chain.resample(paths[m])
        chain.remove(paths[m])
        Dm = E.detector_input(Rm)
        resR, resD = Rm - Ro, Dm - Do
        rec[m]["R"] = E.stage_record("R", resR, Rm, Ro, mk_r, zr, cal, sim.device, cr, spr[0], spr[1], cache_r)
        rec[m]["D"] = E.stage_record("D", resD, Dm, Do, mk_r, zr, cal, sim.device, cr, spr[0], spr[1], cache_r,
                                     extra=E.clip_extras("D", orig=Ro, deg=Rm))
        del Rm, Dm, resR, resD
    parse = max((abs(n["nps_variance"] / n["roi_variance"] - 1.0) for m in MODELS for st in E.STAGES
                 for n in [rec[m][st].get("nps")] if n and n["roi_variance"] > 0), default=0.0)
    if parse > 1e-6:
        return None, f"NPS integral differs from the ROI variance by {parse:.2e}"
    c = cell_of(uid, mz, meta)
    out = {"uid": uid, "fold": int(s["fold"]), "cell": list(c), "kernel_dicom": (meta.get(uid) or {}).get("kernel"),
           "kernel_pida": kname, "kernel_pida_exact": exact, "sigma_d0.1": (mz.get(uid) or {}).get("sigma_d0.1"),
           "pida_magnitude_hu": m_g, "check_v4_max_hu": dv4, "check_v4_flip": flip, "parseval_max_rel": parse,
           "px_mm": float(sx), "n_slices_native": int(Z), "n_slices_resampled": int(Ro.shape[0]), "images": rec,
           "seconds": time.time() - t1}
    json.dump(E.jsonable(out), open(os.path.join(out_dir, uid + ".json"), "w"))
    if zfig is not None:
        np.savez_compressed(os.path.join(os.path.dirname(out_dir), "ec1_bone_slice.npz"), full=vol[zfig],
                            tissue=tissue[zfig], lung=lung[zfig], sp=np.array([sx, sy]), **fig)
        json.dump({"uid": uid, "slice": zfig, "sigma_d0.1": (mz.get(uid) or {}).get("sigma_d0.1"),
                   "kernel": (meta.get(uid) or {}).get("kernel"),
                   "rule": "selected BONE scan with sigma_d0.1 closest to the BONE median; largest lung slice"},
                  open(os.path.join(os.path.dirname(out_dir), "ec1_bone_slice.json"), "w"), indent=1)
    return out, None


def analyse(out_root, mz, meta):
    files = sorted(glob.glob(os.path.join(out_root, "luna", "*.json")))
    rows = [json.load(open(f)) for f in files]
    if not rows:
        sys.exit("no E-C1 scan records yet")
    groups = {"all (subset)": rows, "BONE": [r for r in rows if r["cell"][0] == "BONE"],
              "other": [r for r in rows if r["cell"][0] == "other"],
              "<=150": [r for r in rows if r["cell"][1] == "<=150"], ">150": [r for r in rows if r["cell"][1] == ">150"]}
    for c in QUOTA:
        groups[f"{c[0]} {c[1]}"] = [r for r in rows if tuple(r["cell"]) == c]
    S = {"n_scans": len(rows), "stages": E.STAGE_NAME, "models": list(MODELS), "reference": "M5",
         "subset_rule": "stratified, crc32(uid|EC1) order, quotas " + str({f"{k[0]} {k[1]}": v for k, v in QUOTA.items()}),
         "checks": {"v4_max_hu": max((r["check_v4_max_hu"] or 0.0) for r in rows),
                    "v4_flips": sorted({str(r["check_v4_flip"]) for r in rows}),
                    "parseval_max_rel": max(r["parseval_max_rel"] for r in rows)},
         "groups": {}}
    for g, rr in groups.items():
        if not rr:
            continue
        S["groups"][g] = {"n": len(rr), "summary": E.summarize([r["images"] for r in rr], MODELS, "M5")}
        E.print_rnr_table(S["groups"][g]["summary"], MODELS, "M5",
                          f"LUNA16 {g} ({len(rr)} scans): RNR (median) and lung SD error vs M5 at each stage")
    low = [r["images"] for r in groups["<=150"]]
    if low:
        ratio = [E.get(r["M2"]["D"], "lung.sd") / E.get(r["M5"]["D"], "lung.sd") for r in low]
        rnr2, rnr5 = E.nanmed([E.get(r["M2"]["D"], "rnr") for r in low]), E.nanmed([E.get(r["M5"]["D"], "rnr")
                                                                                     for r in low])
        ae = {m: E.nanmed([abs(E.err_pct(E.get(r[m]["D"], "lung.sd"), E.get(r["M5"]["D"], "lung.sd"))) for r in low])
              for m in ("M2", "M4")}
        rule = {"a_ratio_M2_M5_lung_sd_D": E.nanmed(ratio), "a_triggered": E.nanmed(ratio) < 1.15,
                "b_rnr_M2_D": rnr2, "b_rnr_M5_D": rnr5, "b_triggered": abs(rnr2 / rnr5 - 1.0) < 0.10,
                "c_abs_lung_err_M2_D": ae["M2"], "c_abs_lung_err_M4_D": ae["M4"], "c_triggered": ae["M4"] >= ae["M2"]}
        rule["EC2_raised_to_P0"] = bool(rule["a_triggered"] or rule["b_triggered"] or rule["c_triggered"])
        S["EC2_rule_<=150_at_D"] = rule
        print(f"\nE-C2 rule (<= 150 HU, detector input): (a) lung SD M2/M5 {rule['a_ratio_M2_M5_lung_sd_D']:.3f} "
              f"(< 1.15? {rule['a_triggered']}); (b) RNR M2 {rnr2:.3f} vs M5 {rnr5:.3f} (within 10 %? "
              f"{rule['b_triggered']}); (c) |lung error| M4 {ae['M4']:.1f} % vs M2 {ae['M2']:.1f} % (M4 >= M2? "
              f"{rule['c_triggered']}) -> E-C2 {'RAISED TO P0' if rule['EC2_raised_to_P0'] else 'stays P1'}")
    json.dump(E.jsonable(S), open(os.path.join(out_root, "ec1_luna_summary.json"), "w"), indent=1)
    print(f"\nchecks: resampled original vs evaluated volumes max {S['checks']['v4_max_hu']:.3f} HU, flips "
          f"{S['checks']['v4_flips']}; Parseval {S['checks']['parseval_max_rel']:.1e}")
    print(f"written: {os.path.join(out_root, 'ec1_luna_summary.json')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--all", action="store_true", help="all 888 scans instead of the stratified subset")
    ap.add_argument("--max-scans", type=int, default=0, help="trial only")
    ap.add_argument("--kernels", default=os.path.join(HERE, "..", "..", "noise_models", "dicaugment_kernels"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analysis", action="store_true")
    a = ap.parse_args()
    out_root = os.path.join(OUT1, "ec1_chain")
    out_dir = os.path.join(out_root, "luna")
    os.makedirs(out_dir, exist_ok=True)
    mz, meta = a5a()
    if a.analysis:
        analyse(out_root, mz, meta)
        return
    from noise_simulator import NoiseSimulator, merge_config
    cfg = json.load(open(CONFIG_NOISE))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    cpu_sim = NoiseSimulator(merge_config(cfg), device="cpu")     # as E2P.3 (estimator only)
    aud = json.load(open(os.path.join(OUT1, "r3_factorial", "audit_ceiling_a.json")))
    pida_info = json.load(open(os.path.join(STEP4, "PIDA_global_d10", "generation_info.json")))
    sel, cells, pick, med = select(all_scans(), mz, meta, a.all)
    print(f"strata (all 888): { {f'{k[0]} {k[1]}': v for k, v in sorted(cells.items())} }; selected {len(sel)} scans"
          f"{' (all)' if a.all else ''}; Fig. 3 BONE example: {pick} (BONE median sigma_d0.1 {med:.1f} HU)"
          f"{'; SMOKE TEST: scipy, not MONAI' if E.SMOKE else ''}", flush=True)
    chain = E.Chain(os.path.join(out_root, f"tmp_{os.getpid()}"))
    t0, n = time.time(), 0
    for k in a.folds:
        part = [s for s in sel if int(s["fold"]) == k]
        if a.max_scans:
            part = part[: a.max_scans]
        for i, s in enumerate(part, 1):
            if os.path.exists(os.path.join(out_dir, s["uid"] + ".json")):
                continue
            r, err = process(s, a, sim, cpu_sim, mz, meta, aud, pida_info, chain, out_dir, pick)
            if err:
                chain.cleanup()
                E.stop(f"{s['uid']}: {err}")
            n += 1
            im = r["images"]
            g = lambda m, st: im[m][st]["rnr"]  # noqa: E731
            print(f"  fold {k} [{i}/{len(part)}] {s['uid'][-12:]} {r['cell'][0]} {r['cell'][1]} | RNR G/F/R/D M5 "
                  f"{g('M5', 'G'):.2f}/{g('M5', 'F'):.2f}/{g('M5', 'R'):.2f}/{g('M5', 'D'):.2f} | M2 "
                  f"{g('M2', 'G'):.2f}/{g('M2', 'F'):.2f}/{g('M2', 'R'):.2f}/{g('M2', 'D'):.2f} | PIDA "
                  f"{g('PIDA_global', 'G'):.2f}/{g('PIDA_global', 'D'):.2f} | v4 {r['check_v4_max_hu']:.2f} HU | "
                  f"check OK | {r['seconds']:.0f} s", flush=True)
    chain.cleanup()
    print(f"\n{n} scans in {(time.time() - t0) / 60:.0f} min; when every shard is done: python ec1_chain_luna16.py "
          f"--analysis")


if __name__ == "__main__":
    main()
