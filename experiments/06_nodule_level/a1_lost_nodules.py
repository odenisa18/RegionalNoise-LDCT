#!/usr/bin/env python3
"""A1: fate of each nodule and individual analysis of the lost nodules (no new inference).

For ALL 1186 nodules: diameter, size group (3-<4, 4-<6, 6-<8, 8-<15, >=15 mm; cut-offs aligned with Lung-RADS, no
categories assigned); maximum detector score within the nodule radius at the original and at 50/25/10 % (official
LUNA16 rule); LOCATION: distance from the nodule to the lung wall, from a lung mask computed on the original CT
("juxtapleural" = centre-to-wall distance - radius <= 1 mm); fate (kept / lost / recovered / missed) at each dose and
threshold (fixed 0.4263 and, if A3 ran, per_fold and intern_comun).
For LOST (and recovered) nodules: the nearest candidate above threshold at low dose and its distance in radii
(<= 1.5 radii suggests a localisation shift), and cropped images (48 mm, axial + coronal), original vs low dose; the
low dose is REGENERATED with the step-4 seed (GPU; --fara-doza-mica skips it).
Outputs in <rezultate/pas7/a1>: noduli_toate.csv, noduli_pierduti.csv, a1_rezumat.json, imagini/*.png.

  python a1_lost_nodules.py --procese 8                    # tables + lung mask (CPU, ~1-2 h)
  python a1_lost_nodules.py --imagini                      # + images of the lost nodules (GPU, ~1 h)
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

from nodule_common import (CONDS, CONFIG_ZGOMOT, FRAC, ORIG, PAS7, SIM_DIR, load_annotations, load_candidates,
                        load_scans, load_thresholds, nodule_table, per_scan_all, read_csv, stable, thr_for, write_csv)

OUT = os.path.join(PAS7, "a1")
JUXTA_MM = 1.0


def lung_wall_distance(uid, nodules):
    """Distance (mm) from each nodule centre to the lung wall, minus the radius. Simple mask: internal air
    (< -400 HU) not touching the image border, the 1-2 largest components, closing + hole filling per slice."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    img = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
    arr = sitk.GetArrayFromImage(img)[:, ::2, ::2]
    sx, sy, sz = img.GetSpacing()
    sx, sy = 2 * sx, 2 * sy
    lab, n = ndi.label(arr < -400)
    border = set(np.unique(np.concatenate([lab[:, 0, :].ravel(), lab[:, -1, :].ravel(),
                                           lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    order = [i + 1 for i in np.argsort(sizes)[::-1] if (i + 1) not in border]
    keep = [l for l in order[:2] if sizes[l - 1] >= 0.1 * sizes[order[0] - 1]] if order else []
    mask = np.isin(lab, keep)
    r_px = max(2, int(round(8.0 / sx)))  # ~8 mm: includes wall-attached nodules and hilar vessels
    yy, xx = np.mgrid[-r_px:r_px + 1, -r_px:r_px + 1]
    disk = (xx ** 2 + yy ** 2) <= r_px ** 2
    for z in range(mask.shape[0]):
        if mask[z].any():
            mask[z] = ndi.binary_fill_holes(ndi.binary_closing(mask[z], structure=disk))
    edt = ndi.distance_transform_edt(mask, sampling=(sz, sy, sx))
    out = []
    for (x, y, z, d) in nodules:
        ci = img.TransformPhysicalPointToContinuousIndex((x, y, z))  # (i, j, k) = (x, y, z) in voxeli nativi
        k, j, i = int(round(ci[2])), int(round(ci[1] / 2)), int(round(ci[0] / 2))
        inside = 0 <= k < edt.shape[0] and 0 <= j < edt.shape[1] and 0 <= i < edt.shape[2]
        dc = float(edt[k, j, i]) if inside else 0.0
        out.append({"dist_center_wall_mm": dc, "dist_wall_mm": dc - d / 2.0, "in_lung_mask": bool(inside and mask[k, j, i])})
    return uid, out


def _worker(args):
    try:
        return lung_wall_distance(*args)
    except Exception as e:  # noqa: BLE001
        return args[0], {"error": str(e)}


def nearest_candidate(cands, x, y, z, thr):
    best = (float("inf"), 0.0)
    for (cx, cy, cz, p) in cands:
        if p >= thr:
            dd = math.sqrt((cx - x) ** 2 + (cy - y) ** 2 + (cz - z) ** 2)
            if dd < best[0]:
                best = (dd, p)
    return best


def make_images(rows_lost, ann_cands, args):
    """Cropped images: original vs regenerated low dose (same seed as step 4)."""
    import SimpleITK as sitk
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    sim = None
    if not args.fara_doza_mica:
        sys.path.insert(0, SIM_DIR)
        from noise_simulator import NoiseSimulator, merge_config
        cfg = json.load(open(CONFIG_ZGOMOT))
        cfg.pop("_calibration_info", None)
        sim = NoiseSimulator(merge_config(cfg), device=args.device)
    img_dir = os.path.join(OUT, "imagini")
    os.makedirs(img_dir, exist_ok=True)
    by_scan = {}
    for r in rows_lost:
        by_scan.setdefault(r["seriesuid"], []).append(r)
    for n_s, (uid, rs) in enumerate(sorted(by_scan.items()), 1):
        ref = sitk.ReadImage(os.path.join(ORIG, uid + ".mhd"))
        vol = sitk.GetArrayFromImage(ref).astype(np.float32)
        sx, sy, sz = ref.GetSpacing()
        noisy = {}
        if sim is not None:
            sinos, calib = sim.project_volume(vol, sx, sy, log=lambda *_: None)
            for c in sorted({r["conditie"] for r in rs}):
                f = FRAC[c]
                noisy[c] = sim.add_noise(vol, sinos, calib["I0"], f, sx, sy, stable(uid, "pas3", f))
            del sinos
        for r in rs:
            ci = ref.TransformPhysicalPointToContinuousIndex((r["coordX"], r["coordY"], r["coordZ"]))
            i, j, k = int(round(ci[0])), int(round(ci[1])), int(round(ci[2]))
            half = int(round(24.0 / sx))
            halfz = int(round(24.0 / sz))
            vols = [("original", vol)] + ([(r["conditie"], noisy[r["conditie"]])] if r["conditie"] in noisy else [])
            fig, ax = plt.subplots(2, len(vols), figsize=(3.2 * len(vols), 6.4), squeeze=False)
            for col, (name, v) in enumerate(vols):
                ax_ = v[k, max(0, j - half): j + half, max(0, i - half): i + half]
                co = v[max(0, k - halfz): k + halfz, j, max(0, i - half): i + half]
                ax[0, col].imshow(ax_, cmap="gray", vmin=-1000, vmax=400)
                ax[0, col].add_patch(Circle((min(i, half), min(j, half)), r["diameter_mm"] / 2 / sx, fill=False,
                                            color="#eb6834", lw=1))
                ax[1, col].imshow(co, cmap="gray", vmin=-1000, vmax=400, aspect=sz / sx)
                sc = r["score_original"] if name == "original" else r[f"score_{name}"]
                ax[0, col].set_title(f"{name}: scor {sc:.2f}", fontsize=9)
                for a_ in ax[:, col]:
                    a_.set_xticks([])
                    a_.set_yticks([])
            fig.suptitle(f"{uid[-10:]} nodule {r['nodule']} | {r['diameter_mm']:.1f} mm | {r['prag_variant']} "
                         f"{r['statut']} at {r['conditie']} | wall {r['dist_wall_mm']:.1f} mm", fontsize=9)
            fig.tight_layout()
            fn = f"{r['statut']}_{r['conditie']}_{r['prag_variant']}_{r['diameter_mm']:05.1f}mm_{uid[-10:]}_n{r['nodule']}.png"
            fig.savefig(os.path.join(img_dir, fn), dpi=110)
            plt.close(fig)
        print(f"  images [{n_s}/{len(by_scan)}] {uid[-12:]}: {len(rs)} nodules", flush=True)
        if sim is not None:
            import torch
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procese", type=int, default=8, help="CPU processes for the lung mask")
    ap.add_argument("--imagini", action="store_true", help="also make the images of lost/recovered nodules")
    ap.add_argument("--fara-doza-mica", action="store_true", help="images of the original only (no GPU)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    series, fold_of = load_scans()
    ann, exc = load_annotations()
    cands = {c: load_candidates(c) for c in CONDS}
    per = per_scan_all(series, ann, exc, cands)
    rows = nodule_table(series, fold_of, ann, per)
    thrs = load_thresholds()
    print(f"{len(series)} scans, {len(rows)} nodules; thresholds: {', '.join(thrs)}", flush=True)

    # location: distance to the lung wall (resumable cache)
    cache_p = os.path.join(OUT, "perete_plaman.json")
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    todo = [s for s in series if ann.get(s) and s not in cache]
    if todo:
        print(f"lung mask on {len(todo)} scans with nodules ({args.procese} processes)...", flush=True)
        with Pool(args.procese) as pool:
            for n, (uid, res) in enumerate(pool.imap_unordered(_worker, [(s, ann[s]) for s in todo]), 1):
                cache[uid] = res
                if n % 25 == 0 or n == len(todo):
                    json.dump(cache, open(cache_p, "w"))
                    print(f"  {n}/{len(todo)}", flush=True)
    errs = [s for s, v in cache.items() if isinstance(v, dict)]
    if errs:
        print(f"WARNING: the mask failed on {len(errs)} scans, e.g. {errs[0]}: {cache[errs[0]]['error']}")
    for r in rows:
        v = cache.get(r["seriesuid"])
        loc = v[r["nodule"]] if isinstance(v, list) else {}
        r["dist_wall_mm"] = loc.get("dist_wall_mm", float("nan"))
        r["juxtapleural"] = int(r["dist_wall_mm"] <= JUXTA_MM) if loc else ""

    # fate at each dose and threshold
    lost_rows = []
    summary = {}
    for tname, thr in thrs.items():
        summary[tname] = {}
        for r in rows:
            t = thr_for(thr, r["fold"])
            r[f"thr_{tname}"] = t
            r[f"det_original_{tname}"] = int(r["score_original"] >= t)
        for c in CONDS[1:]:
            fate = {"kept": 0, "lost": 0, "recovered": 0, "missed_both": 0}
            lost_d = []
            for r in rows:
                t = r[f"thr_{tname}"]
                x, y = r["score_original"] >= t, r[f"score_{c}"] >= t
                st = "kept" if x and y else "lost" if x else "recovered" if y else "missed_both"
                r[f"fate_{c}_{tname}"] = st
                fate[st] += 1
                if st in ("lost", "recovered"):
                    dist, p = nearest_candidate(cands[c].get(r["seriesuid"], []), r["coordX"], r["coordY"],
                                                r["coordZ"], t)
                    rad = r["diameter_mm"] / 2
                    lr = dict(r)
                    lr.update({"conditie": c, "prag_variant": tname, "statut": st, "prag": t,
                               "nearest_cand_above_thr_mm": dist, "nearest_cand_score": p,
                               "nearest_in_radii": dist / rad if math.isfinite(dist) else float("nan"),
                               "posibila_deplasare": int(st == "lost" and math.isfinite(dist) and dist / rad <= 1.5),
                               "delta_score": r[f"score_{c}"] - r["score_original"]})
                    lost_rows.append(lr)
                    if st == "lost":
                        lost_d.append(lr)
            big = [x for x in lost_d if x["diameter_mm"] >= 10]
            summary[tname][c] = {
                "soarta": fate, "pierduti_sub_6mm": sum(1 for x in lost_d if x["diameter_mm"] < 6),
                "pierduti_peste_10mm": len(big),
                "pierduti_peste_10mm_posibila_deplasare": sum(x["posibila_deplasare"] for x in big),
                "pierduti_juxtapleurali": sum(1 for x in lost_d if x.get("juxtapleural") == 1),
                "pierduti_posibila_deplasare_total": sum(x["posibila_deplasare"] for x in lost_d),
                "diametru_median_pierduti": float(np.median([x["diameter_mm"] for x in lost_d])) if lost_d else None,
                "pierduti_pe_grupe": {b: sum(1 for x in lost_d if x["size_bin"] == b)
                                      for b in sorted({r["size_bin"] for r in rows})}}
    write_csv(os.path.join(OUT, "noduli_toate.csv"), rows)
    cols = ["conditie", "prag_variant", "statut", "seriesuid", "nodule", "fold", "diameter_mm", "size_bin",
            "dist_wall_mm", "juxtapleural", "score_original", "score_doza_50", "score_doza_25", "score_doza_10",
            "delta_score", "prag", "nearest_cand_above_thr_mm", "nearest_in_radii", "nearest_cand_score",
            "posibila_deplasare", "coordX", "coordY", "coordZ"]
    lost_rows.sort(key=lambda x: (x["prag_variant"], x["conditie"], x["statut"], -x["diameter_mm"]))
    write_csv(os.path.join(OUT, "noduli_pierduti.csv"), lost_rows, cols)
    jx = [r for r in rows if r["juxtapleural"] != ""]
    summary["localizare"] = {"noduli_cu_masca": len(jx), "juxtapleurali": sum(r["juxtapleural"] for r in jx),
                             "criteriu": f"distanta centru-perete - raza <= {JUXTA_MM} mm (masca automata, de verificat vizual pe un esantion)"}
    json.dump(summary, open(os.path.join(OUT, "a1_rezumat.json"), "w"), indent=1)

    print(f"\nLocation: {summary['localizare']['juxtapleurali']} of {len(jx)} nodules touch the lung wall")
    for tname in thrs:
        print(f"[threshold {tname}]")
        for c in CONDS[1:]:
            s = summary[tname][c]
            f = s["soarta"]
            print(f"  {c}: lost {f['lost']} (under 6 mm {s['pierduti_sub_6mm']}, >=10 mm {s['pierduti_peste_10mm']}"
                  f" of which possible shift {s['pierduti_peste_10mm_posibila_deplasare']}, juxtapleural "
                  f"{s['pierduti_juxtapleurali']}), recovered {f['recovered']}")
    print(f"Written: {OUT}/noduli_toate.csv, noduli_pierduti.csv, a1_rezumat.json")

    if args.imagini:
        sel = [r for r in lost_rows if r["prag_variant"] in ("fix", "per_fold")]
        uniq = {}
        for r in sel:  # one image per (nodule, dose, status); per_fold preferred if present
            key = (r["seriesuid"], r["nodule"], r["conditie"], r["statut"])
            if key not in uniq or r["prag_variant"] == "per_fold":
                uniq[key] = r
        print(f"\nimages for {len(uniq)} lost/recovered nodules...", flush=True)
        make_images(list(uniq.values()), cands, args)
        print(f"Images: {OUT}/imagini/")


if __name__ == "__main__":
    main()
