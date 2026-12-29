#!/usr/bin/env python3
"""E-M1, stage A: audit of the Mayo chest lesion annotations and feasibility of a task-based check. CPU, ~10 min.

Written 29 Dec 2026, before the run (answer to the review of 29 Dec 2026, section 4.2 stage A and 4.3: "audit and feasibility now").
No detector runs here. Annotation file (not redistributed in this repository; pass it with --lesions):
data_tcia/mayo_chest_lesions.csv, extracted unchanged (except the embedded
image column) from the chest sheet of the current TCIA clinical-data file of LDCT-and-Projection-data (version 8,
2026/11/09, which corrects lesion coordinates of 8 chest cases; earlier TCIA versions also corrected the z axis of the
Siemens data and a fractional pixel shift between full- and low-dose images). Location format:
"R <radius px> c <x px> <y px> <slice>".

For every lesion of a patient present in data/mayo_chest (all 50 local patients; the 40 test patients are flagged):
  * the DICOM geometry of the original-exposure series (full_dose) and of the 10 % series (low_dose): shape,
    spacing, SeriesInstanceUID, InstanceNumber and ImagePositionPatient per slice; which series the annotation's
    SeriesUID names;
  * the slice convention, tested on the image rather than assumed: z = slice, slice - 1, Z - 1 - slice, Z - slice,
    or the slice whose InstanceNumber equals the value, each with (x = column, y = row) and with x and y swapped.
    Per convention: contrast = mean HU in the disc of the annotated radius minus mean HU in the ring [2r, 3r]. The
    convention retained is the one with the largest share of lesions with contrast > 100 HU (ties: the larger median
    contrast); it is retained for all lesions together (no per-lesion choice);
  * size: diameter in mm = 2 x radius x pixel spacing; type from the Diagnosis column;
  * whether the lesion lies inside the 48 central slices used for the noise validation;
  * a 96 x 96 crop (lung window) of every lesion, with the annotated circle, for a visual comparison with the TCIA
    snapshots (Snapshot_Filename).
Fixed now for stage B (review, section 4.2): the detector is the one trained on LUNA16, without any change; all 10
fold models are applied to every Mayo condition and reported per model and as the mean over models; no model is
chosen after seeing Mayo results. CPM / FROC only if this audit shows the annotations can be treated as complete
for false-positive counting; the sheet itself does not state that every nodule was marked.
Output: 02_mayo_validation/results_mayo/em1_audit/{em1_lesions.csv, em1_feasibility.json, png/}

  cd ~/project/09_factorial_and_pida
  python em1_mayo_annotation_audit.py --mayo ~/project/data/mayo_chest
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

from revision_common import P2

sys.path.insert(0, P2)
HERE = os.path.dirname(os.path.abspath(__file__))
CONTRAST_HU = 100.0
CONVS = [(s, o) for s in ("slice", "slice-1", "Z-1-slice", "Z-slice", "InstanceNumber") for o in ("xy", "yx")]


def read_series(folder):
    import SimpleITK as sitk
    r = sitk.ImageSeriesReader()
    ids = r.GetGDCMSeriesIDs(folder)
    if not ids:
        raise FileNotFoundError(folder)
    files = r.GetGDCMSeriesFileNames(folder, ids[0])
    r.SetFileNames(files)
    r.MetaDataDictionaryArrayUpdateOn()
    r.LoadPrivateTagsOn()
    img = r.Execute()

    def tag(i, t):
        return r.GetMetaData(i, t).strip() if r.HasMetaDataKey(i, t) else ""
    inst = [int(float(tag(i, "0020|0013"))) if tag(i, "0020|0013") else None for i in range(len(files))]
    posz = [float(tag(i, "0020|0032").split("\\")[2]) if tag(i, "0020|0032") else None for i in range(len(files))]
    return {"arr": sitk.GetArrayFromImage(img).astype(np.float32), "spacing": list(img.GetSpacing()),
            "origin": list(img.GetOrigin()), "direction": list(img.GetDirection()), "instance": inst, "pos_z": posz,
            "series_uid": tag(0, "0020|000e"), "n_series_in_folder": len(ids), "kernel": tag(0, "0018|1210"),
            "slice_thickness": tag(0, "0018|0050")}


def parse_loc(s):
    v = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]
    if len(v) < 4:
        raise ValueError(s)
    return {"r": v[0], "x": v[1], "y": v[2], "slice": v[3]}


def z_of(conv, k, ser):
    Z = ser["arr"].shape[0]
    k = int(round(k))
    z = {"slice": k, "slice-1": k - 1, "Z-1-slice": Z - 1 - k, "Z-slice": Z - k}.get(conv)
    if conv == "InstanceNumber":
        z = ser["instance"].index(k) if k in ser["instance"] else None
    return z if z is not None and 0 <= z < Z else None


def contrast(sl, row, col, r):
    H, W = sl.shape
    yy, xx = np.ogrid[:H, :W]
    d = np.hypot(yy - row, xx - col)
    disc, ring = d <= max(r, 1.0), (d >= 2 * r) & (d <= 3 * r)
    if not disc.any() or not ring.any():
        return float("nan"), float("nan"), float("nan")
    return float(sl[disc].mean() - sl[ring].mean()), float(sl[disc].mean()), float(np.median(sl[ring]))


def crop_png(path, sl, row, col, r, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = 48
    r0, c0 = int(round(row)) - h, int(round(col)) - h
    pad = np.pad(sl, h, constant_values=-1024)
    cr = pad[r0 + h: r0 + 3 * h, c0 + h: c0 + 3 * h]
    fig, ax = plt.subplots(figsize=(2.2, 2.4))
    ax.imshow(np.clip(cr, -1350, 150), cmap="gray", vmin=-1350, vmax=150, interpolation="nearest")
    ax.add_patch(plt.Circle((col - c0, row - r0), r, fill=False, color="yellow", lw=0.8))
    ax.set_title(title, fontsize=6)
    ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", required=True)
    ap.add_argument("--lesions", default=os.path.join(HERE, "data_tcia", "mayo_chest_lesions.csv"))
    ap.add_argument("--results", default=os.path.join(P2, "results_mayo"))
    ap.add_argument("--nz", type=int, default=48)
    a = ap.parse_args()
    from compare_with_mayo import split_patients
    out = os.path.join(a.results, "em1_audit")
    os.makedirs(os.path.join(out, "png"), exist_ok=True)
    rows = list(csv.DictReader(open(a.lesions, encoding="utf-8")))
    pats, calib, valid = split_patients(a.mayo)
    loc_col = [k for k in rows[0] if k.startswith("Location")][0]
    by_case = {}
    for r in rows:
        by_case.setdefault(r["Case"], []).append(r)
    print(f"{len(rows)} lesion rows in the sheet ({len(by_case)} cases); local Mayo patients {len(pats)} "
          f"(test {len(valid)}, calibration {len(calib)})", flush=True)
    t0 = time.time()
    L, P = [], {}
    for pid in pats:
        f = read_series(os.path.join(a.mayo, pid, "full_dose"))
        lo = read_series(os.path.join(a.mayo, pid, "low_dose"))
        Z = f["arr"].shape[0]
        z0 = max(0, Z // 2 - a.nz // 2)
        P[pid] = {"set": "test" if pid in valid else "calibration", "n_lesions": len(by_case.get(pid, [])),
                  "shape": list(f["arr"].shape), "spacing_mm": f["spacing"], "kernel": f["kernel"],
                  "slice_thickness_mm": f["slice_thickness"], "z_extent_mm": float(f["spacing"][2] * Z),
                  "same_geometry_full_low": bool(f["arr"].shape == lo["arr"].shape
                                                 and np.allclose(f["spacing"], lo["spacing"], atol=1e-3)
                                                 and np.allclose(f["origin"], lo["origin"], atol=1e-2)),
                  "instance_numbers_monotonic": bool(all(np.diff([i for i in f["instance"] if i is not None]) > 0)
                                                     or all(np.diff([i for i in f["instance"] if i is not None]) < 0)),
                  "first_last_instance": [f["instance"][0], f["instance"][-1]], "central_slices": [z0, z0 + a.nz]}
        for r in by_case.get(pid, []):
            loc = parse_loc(r[loc_col])
            rec = {"patient": pid, "set": P[pid]["set"], "lesion_id": r["Lesion_ID"], "diagnosis": r["Diagnosis"],
                   "manufacturer": r["Manufacturer"], "snapshot": r["Snapshot_Filename"],
                   "series_named": "full_dose" if r["SeriesUID"] == f["series_uid"] else
                   "low_dose" if r["SeriesUID"] == lo["series_uid"] else "other",
                   "radius_px": loc["r"], "x": loc["x"], "y": loc["y"], "slice": loc["slice"],
                   "diameter_mm": 2.0 * loc["r"] * f["spacing"][0], "Z": Z}
            for conv, order in CONVS:
                z = z_of(conv, loc["slice"], f)
                row, col = (loc["y"], loc["x"]) if order == "xy" else (loc["x"], loc["y"])
                c, dm, rm = contrast(f["arr"][z], row, col, loc["r"]) if z is not None else (np.nan,) * 3
                rec[f"{conv}|{order}.z"] = z
                rec[f"{conv}|{order}.contrast"] = c
                rec[f"{conv}|{order}.disc_hu"] = dm
                rec[f"{conv}|{order}.ring_hu"] = rm
            L.append(rec)
        sz = f["spacing"][2]
        del f, lo
        print(f"  {pid} ({P[pid]['set']}): {Z} slices, {sz:.2f} mm, {P[pid]['n_lesions']} lesions | "
              f"{time.time() - t0:.0f} s", flush=True)
    # one convention for all lesions
    score = {}
    for conv, order in CONVS:
        c = np.array([x[f"{conv}|{order}.contrast"] for x in L], float)
        score[f"{conv}|{order}"] = {"share_contrast_gt_100": float(np.mean(c > CONTRAST_HU)) if c.size else 0.0,
                                    "median_contrast": float(np.nanmedian(c)) if np.isfinite(c).any() else float("nan"),
                                    "n_in_range": int(np.isfinite(c).sum())}
    best = max(score, key=lambda k: (score[k]["share_contrast_gt_100"], np.nan_to_num(score[k]["median_contrast"],
                                                                                      nan=-1e9)))
    conv, order = best.split("|")
    for x in L:
        x["retained_convention"] = best
        x["z"] = x[f"{best}.z"]
        x["contrast_hu"] = x[f"{best}.contrast"]
        x["visible"] = bool(np.isfinite(x["contrast_hu"]) and x["contrast_hu"] > CONTRAST_HU)
        x["in_central_48"] = bool(x["z"] is not None and P[x["patient"]]["central_slices"][0] <= x["z"]
                                  < P[x["patient"]]["central_slices"][1])
    # second pass: the crops, with the retained convention (one series in memory at a time)
    for pid in sorted({x["patient"] for x in L}):
        arr = read_series(os.path.join(a.mayo, pid, "full_dose"))["arr"]
        for x in (x for x in L if x["patient"] == pid and x["z"] is not None):
            row, col = (x["y"], x["x"]) if order == "xy" else (x["x"], x["y"])
            crop_png(os.path.join(out, "png", f"{x['patient']}_{x['lesion_id']}.png"), arr[x["z"]], row, col,
                     x["radius_px"], f"{x['patient']} #{x['lesion_id']} z={x['z']} {x['diameter_mm']:.1f} mm "
                     f"{x['contrast_hu']:+.0f} HU\n{x['diagnosis'][:28]}")
        del arr
    cols = list(dict.fromkeys(k for x in L for k in x))
    with open(os.path.join(out, "em1_lesions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(L)
    test = [x for x in L if x["set"] == "test"]
    diam = np.array([x["diameter_mm"] for x in test], float)
    S = {"sheet_rows": len(rows), "sheet_cases": len(by_case), "local_patients": len(pats),
         "lesions_local": len(L), "lesions_test": len(test),
         "test_patients_with_lesions": sorted({x["patient"] for x in test}),
         "test_patients_without_lesions": sorted(p for p in valid if not P[p]["n_lesions"]),
         "conventions": score, "retained_convention": best,
         "share_visible_test": float(np.mean([x["visible"] for x in test])) if test else float("nan"),
         "series_named": {k: sum(1 for x in L if x["series_named"] == k) for k in ("full_dose", "low_dose", "other")},
         "diameter_mm_test": {"median": float(np.median(diam)) if diam.size else None,
                              "min": float(diam.min()) if diam.size else None,
                              "max": float(diam.max()) if diam.size else None},
         "diagnosis_test": {d: sum(1 for x in test if x["diagnosis"] == d) for d in sorted({x["diagnosis"] for x in test})},
         "in_central_48_test": int(sum(x["in_central_48"] for x in test)),
         "patients": P,
         "completeness": "not stated by the sheet: the rows are the lesions recorded by the unblinded thoracic "
                         "radiologist on the original-exposure images (Source_of_Truth = 10); no statement that every "
                         "nodule was marked, so CPM / FROC are not computed unless decided otherwise",
         "stage_B_fixed": "LUNA16-trained RetinaNet, all 10 fold models, every Mayo condition, reported per model and "
                          "as the mean over models; no model selected after seeing Mayo results"}
    json.dump(S, open(os.path.join(out, "em1_feasibility.json"), "w"), indent=1)
    print(f"\nconventions (share with contrast > {CONTRAST_HU:.0f} HU, median contrast):")
    for k, v in sorted(score.items(), key=lambda kv: -kv[1]["share_contrast_gt_100"]):
        print(f"  {k:22s} {100 * v['share_contrast_gt_100']:5.1f} %  {v['median_contrast']:+7.0f} HU  "
              f"({v['n_in_range']} in range)")
    print(f"retained: {best}; test patients: {len(test)} lesions in {len(S['test_patients_with_lesions'])} patients, "
          f"{100 * S['share_visible_test']:.0f} % visible; {len(S['test_patients_without_lesions'])} test patients "
          f"without lesions; series named {S['series_named']}; diameters {S['diameter_mm_test']}")
    print(f"DONE in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
