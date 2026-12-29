"""E-C1 (clipping and noise-matching audit): shared functions. Written 29 Dec 2026, before any E-C1 run.

Answers the review of 29 Dec 2026 (section 3, P0.1, and section 6). The order of the operations below was read from the code
that produced every detection result of the article (not assumed):

  G  generated noise on the native grid, before any clipping
       M1-M4: generate_m1_m4 (raw, z-correlated); M5: sim.add_noise with the floor switched off;
       PIDA: P.add_pida_zhw (PIDA truncates its field to integers itself and has no floor)
  F  the -1024 HU floor of the simulator (sim._finish): max(X + N, min(-1024, lowest value of X)); voxels of the
       original below -1500 HU are kept as they were. PIDA: no floor (F = G).
  Q  int16 storage, as in step 4 (write_like: rint, int16 .mhd, geometry of the original)
  R  luna16_prepare_images.py (MONAI detection tutorial): LoadImaged(itkreader, affine_lps_to_ras=True),
       EnsureChannelFirstd, EnsureTyped(float16), Orientationd(RAS), Spacingd(pixdim = "spacing" of the training
       configuration, padding_mode="border"; default bilinear interpolation). Here the same Compose runs in-process on
       the same .mhd files; check 1 below compares its output with the volumes used to evaluate the detector.
  D  detector input (luna16_testing.py): ScaleIntensityRanged(a_min=-1024, a_max=300, b_min=0, b_max=1, clip=True),
       then float16 (amp). Reported in HU-equivalent units, x * 1324 - 1024.

The residual at a stage is the degraded image minus the original after the SAME stage, on the same grid (at R and D
both images went through the same chain). At R and D the regions are recomputed on the resampled original with the
same rule (compare_with_mayo.masks), because the masks of the native grid no longer apply.

Indicators per stage and region (lung, soft tissue); review of 29 Dec 2026, section 3.3, items 1-10:
  sd            ordinary SD of the residual per slice (slices with > 400 voxels in the region), median over slices
                (the estimator of Table 3 and of region_sigma)
  sd_pooled     SD of all residual voxels of the region
  mad           robust estimator of the simulator on the residual: 1.4826 * MAD of the high-passed residual
                (Gaussian high-pass, blur_sigma_px of the calibration, in pixels of the current grid), per slice,
                median over slices (min_pixels of the calibration)
  mad_total     the same estimator on the degraded image (total image noise); mad_total_orig on the original
  incr_from_total  sqrt(max(mad_total^2 - mad_total_orig^2, 0)): the incremental noise as seen from the totals
  mean, skew    mean and skewness of the residual (all voxels of the region)
  clipping      F: share of voxels changed by more than 0.5 HU by the floor; D: share of degraded / original voxels
                at the lower (-1024 HU) and upper (300 HU) bounds of the window and share of residual voxels changed by
                more than 0.5 HU by the window (both on the float32 resampled images, so the float16 rounding
                of the detector input is not counted); G: share of degraded voxels below -1024 HU and above 300 HU
  sim_total     the simulator's own tissue estimator on the whole image (measure_noise_hu: its own smoothed tissue
                mask on the degraded image), and sim_incr = sqrt(sim_total^2 - sim_total_orig^2)
  rnr           sd(lung) / sd(tissue); rnr_mad and rnr_incr_total with the other estimators
  nps           TG-233 NPS of the residual in 64 x 64 ROIs inside the body (corners fixed per grid, the same for all
                images of the scan): f_mean, f_peak, f_med, the NPS integral and the mean ROI variance (they must be
                equal, by Parseval: check 3), and the curve normalized by its integral
"""
import json
import math
import os
import shutil
import sys
import zlib

import numpy as np

from revision_common import SIM_DIR, T, CFG

if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

WIN_LO, WIN_HI = -1024.0, 300.0          # ScaleIntensityRanged of luna16_testing.py
WIN_W = WIN_HI - WIN_LO                  # 1324 HU
TOL_CLIP = 0.5                           # HU: a voxel "changed" by a clipping step
MIN_VOX_SD = 400                         # voxels per slice for the ordinary SD (as Table 3)
STAGES = ("G", "F", "Q", "R", "D")
STAGE_NAME = {"G": "generated, before clipping", "F": "after the -1024 HU floor", "Q": "int16 storage",
              "R": "after resampling", "D": "detector input (HU-equivalent)"}
SMOKE = os.environ.get("EC1_SMOKE") == "1"   # laptop smoke test only: scipy instead of MONAI (never on the cluster)


def stop(msg):
    """A failed check: exit code 126, so free_gpu.sh does not start the run again (it retries any other code)."""
    print(f"STOP: {msg}", file=sys.stderr, flush=True)
    print(f"STOP: {msg}", flush=True)
    sys.exit(126)


def crc_order(uid, tag="EC1"):
    return zlib.crc32(f"{uid}|{tag}".encode())


def train_spacing():
    if SMOKE:
        return [0.703125, 0.703125, 1.25]
    cfg = json.load(open(os.path.join(T, CFG)))
    return [float(v) for v in cfg["spacing"]]


# ------------------------------------------------------------------------------------------------ R and D stages
class Chain:
    """The R stage of luna16_prepare_images.py, in-process (same transforms, same arguments, same files)."""

    def __init__(self, workdir):
        self.workdir = workdir
        self.spacing = train_spacing()
        os.makedirs(workdir, exist_ok=True)
        if SMOKE:
            self.tf = None
            return
        import torch
        from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Orientationd, Spacingd
        self.tf = Compose([
            LoadImaged(keys=["image"], image_only=False, meta_key_postfix="meta_dict", reader="itkreader",
                       affine_lps_to_ras=True),
            EnsureChannelFirstd(keys=["image"]),
            EnsureTyped(keys=["image"], dtype=torch.float16),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=self.spacing, padding_mode="border"),
        ])

    def write(self, name, arr, ref, sitk):
        """Q stage: the volume exactly as step 4 stores it (rint, int16, geometry of ref)."""
        from revision_common import write_like
        path = os.path.join(self.workdir, name + ".mhd")
        write_like(arr, ref, path, sitk)
        return path

    def resample(self, path):
        """R stage of one stored volume -> float32 (Z, Y, X) in the layout SimpleITK gives for the saved .nii.gz."""
        if SMOKE:
            import SimpleITK as sitk
            from scipy.ndimage import zoom
            img = sitk.ReadImage(path)
            a = sitk.GetArrayFromImage(img).astype(np.float16).astype(np.float32)
            sx, sy, sz = img.GetSpacing()
            f = (sz / self.spacing[2], sy / self.spacing[1], sx / self.spacing[0])
            return zoom(a, f, order=1, mode="nearest").astype(np.float32)
        d = self.tf({"image": path})
        x = np.asarray(d["image"][0].detach().cpu().numpy() if hasattr(d["image"], "detach") else d["image"][0],
                       dtype=np.float32)
        return np.ascontiguousarray(x.transpose(2, 1, 0))

    def remove(self, path):
        for ext in (".mhd", ".raw"):
            p = path[:-4] + ext
            if os.path.exists(p):
                os.remove(p)

    def cleanup(self):
        shutil.rmtree(self.workdir, ignore_errors=True)


def detector_input(x_hu):
    """D stage: ScaleIntensityRanged(-1024, 300 -> 0, 1, clip=True) and float16, back in HU-equivalent units."""
    x = None
    if not SMOKE:
        try:
            import torch
            from monai.transforms import ScaleIntensityRange
            t = ScaleIntensityRange(a_min=WIN_LO, a_max=WIN_HI, b_min=0.0, b_max=1.0, clip=True)(
                torch.from_numpy(np.ascontiguousarray(x_hu, dtype=np.float32)))
            x = np.asarray(t.detach().cpu().numpy() if hasattr(t, "detach") else t, dtype=np.float32)
        except ImportError:
            x = None
    if x is None:
        x = np.clip((np.asarray(x_hu, np.float32) - WIN_LO) / WIN_W, 0.0, 1.0)
    return x.astype(np.float16).astype(np.float32) * WIN_W + WIN_LO


def match_reference(ours, ref):
    """Check 1: our resampled original vs the volume the detector was evaluated on. A layout difference (axis flip)
    is not a value difference: the flip that matches is returned and applied to nothing (all residuals are computed
    in our own layout). Returns (max abs difference HU, flip axes)."""
    if ours.shape != ref.shape:
        return float("inf"), None
    best = (float("inf"), None)
    for fl in ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
        y = np.flip(ref, fl) if fl else ref
        d = float(np.max(np.abs(ours - y)))
        if d < best[0]:
            best = (d, list(fl))
        if d <= TOL_CLIP:
            break
    return best


# ------------------------------------------------------------------------------------------------ indicators
def _robust_per_slice(x, mask, cal, dev):
    import torch
    from noise_simulator import highpass, robust_sigma
    out = []
    for z0 in range(0, x.shape[0], 16):
        t = torch.from_numpy(np.ascontiguousarray(x[z0: z0 + 16], dtype=np.float32)).to(dev)
        m = torch.from_numpy(np.ascontiguousarray(mask[z0: z0 + 16])).to(dev)
        out.append(robust_sigma(highpass(t, cal["blur_sigma_px"]), m, cal["min_pixels"]))
    return np.concatenate(out) if out else np.array([])


def sim_total(img, cal, dev):
    """The simulator's tissue estimator on a whole image (= denoisere.measure_noise_hu)."""
    import torch
    from noise_simulator import highpass, robust_sigma, smooth_tissue_mask
    vals = []
    for z0 in range(0, img.shape[0], 16):
        hu = torch.from_numpy(np.ascontiguousarray(img[z0: z0 + 16], dtype=np.float32)).to(dev)
        vals.append(robust_sigma(highpass(hu, cal["blur_sigma_px"]), smooth_tissue_mask(hu, cal), cal["min_pixels"]))
    v = np.concatenate(vals)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")


def _skew(x):
    x = np.asarray(x, np.float64)
    s = x.std()
    return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 0 else float("nan")


def nanmed(v):
    v = np.asarray(v, float)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")


def region_indicators(res, deg, mask, cal, dev, orig_mad=None):
    """res, deg, mask: (Z, H, W) arrays of the selected slices. orig_mad = mad_total of the original (cached)."""
    sd = [res[z][mask[z]].std() for z in range(res.shape[0]) if mask[z].sum() > MIN_VOX_SD]
    v = res[mask]
    if v.size < 1000:
        return None
    mad = nanmed(_robust_per_slice(res, mask, cal, dev))
    mt = nanmed(_robust_per_slice(deg, mask, cal, dev))
    r = {"sd": float(np.median(sd)) if sd else float("nan"), "sd_pooled": float(v.std()), "mad": mad,
         "mad_total": mt, "mean": float(v.mean()), "skew": _skew(v), "n_vox": int(v.size)}
    if orig_mad is not None:
        r["mad_total_orig"] = orig_mad
        r["incr_from_total"] = math.sqrt(max(mt ** 2 - orig_mad ** 2, 0.0)) if np.isfinite(mt + orig_mad) else float("nan")
    return r


def orig_mad(orig, mask, cal, dev):
    return nanmed(_robust_per_slice(orig, mask, cal, dev))


def corners_for(body_in, zsel, roi=64, step=32, max_rois=600):
    """ROI corners (index into the selected slices) fully inside body_in; evenly thinned to max_rois."""
    from noise_simulator import roi_corners
    c = [(k, y, x) for k, z in enumerate(zsel) for (y, x) in roi_corners(body_in[z], roi, step)]
    if len(c) > max_rois:
        c = [c[i] for i in np.linspace(0, len(c) - 1, max_rois).astype(int)]
    return c


def nps_record(res_sel, corners, px, py, curve=False):
    from noise_simulator import nps_rois
    if not corners:
        return None
    r = nps_rois(res_sel, None, px, py, roi=64, corners=corners, max_rois=len(corners))
    rv = float(np.mean([res_sel[z, y: y + 64, x: x + 64].astype(np.float64).var() for z, y, x in corners]))
    out = {"f_mean": r["f_mean"], "f_peak": r["f_peak"], "f_med": r["f_med"], "nps_variance": r["variance"],
           "roi_variance": rv, "n_rois": r["n_rois"]}
    if curve:
        ok = np.isfinite(r["nps"])
        out["f"] = r["f"].tolist()
        out["nps_norm"] = (np.where(ok, r["nps"], np.nan) / r["variance"]).tolist() if r["variance"] > 0 else None
    return out


def stage_record(stage, res, deg, orig, mk, zsel, cal, dev, corners, px, py, cache, extra=None, curve=False):
    """All indicators of one image at one stage. res/deg/orig: full (Z, H, W); mk = (tissue, lung, body, body_in) on
    the same grid; zsel = slices used; cache = dict for the original's values at this stage (filled once)."""
    tissue, lung = mk[0], mk[1]
    rs, dg, og = res[zsel], deg[zsel], orig[zsel]
    rec = {}
    for name, m in (("lung", lung[zsel]), ("tissue", tissue[zsel])):
        key = (stage, name)
        if key not in cache:
            cache[key] = orig_mad(og, m, cal, dev)
        r = region_indicators(rs, dg, m, cal, dev, cache[key])
        if r is not None and extra:
            for k, f in extra.items():
                r[k] = f(m, zsel)
        rec[name] = r
    if ("sim", stage) not in cache:
        cache[("sim", stage)] = sim_total(og, cal, dev)
    st = sim_total(dg, cal, dev)
    so = cache[("sim", stage)]
    rec["sim_total"], rec["sim_total_orig"] = st, so
    rec["sim_incr"] = math.sqrt(max(st ** 2 - so ** 2, 0.0)) if np.isfinite(st + so) else float("nan")
    L, Tt = rec.get("lung"), rec.get("tissue")
    ok = L is not None and Tt is not None
    rec["rnr"] = L["sd"] / Tt["sd"] if ok and Tt["sd"] > 0 else float("nan")
    rec["rnr_mad"] = L["mad"] / Tt["mad"] if ok and Tt["mad"] > 0 else float("nan")
    rec["rnr_incr_total"] = (L["incr_from_total"] / Tt["incr_from_total"]
                             if ok and Tt.get("incr_from_total", 0) > 0 else float("nan"))
    rec["nps"] = nps_record(rs, corners, px, py, curve=curve) if corners else None
    return rec


def frac_fn(cond):
    """extra indicator: share of the region's voxels where cond (full-size boolean array) holds."""
    return lambda m, zsel: float(cond[zsel][m].mean()) if m.any() else float("nan")


def clip_extras(stage, G=None, F=None, orig=None, deg=None):
    """The clipping indicators of a stage (review, section 3.3, item 9), as functions of the region mask.
    D: computed on the float32 resampled images (orig, deg = the R-stage images), so that the float16 rounding of
    the detector input (<= 0.33 HU per image) is not counted as clipping."""
    if stage == "G":
        img = orig + G
        return {"below_-1024": frac_fn(img < WIN_LO), "above_300": frac_fn(img > WIN_HI)}
    if stage == "F":
        return {"changed_by_floor": frac_fn(np.abs(F - G) > TOL_CLIP)}
    if stage == "D":
        win = (np.clip(deg, WIN_LO, WIN_HI) - np.clip(orig, WIN_LO, WIN_HI)) - (deg - orig)
        return {"deg_at_lower_bound": frac_fn(deg <= WIN_LO), "deg_at_upper_bound": frac_fn(deg >= WIN_HI),
                "orig_at_lower_bound": frac_fn(orig <= WIN_LO), "orig_at_upper_bound": frac_fn(orig >= WIN_HI),
                "changed_by_window": frac_fn(np.abs(win) > TOL_CLIP)}
    return None


# ------------------------------------------------------------------------------------------------ summaries
FLAT_KEYS = ("lung.sd", "tissue.sd", "lung.sd_pooled", "tissue.sd_pooled", "lung.mad", "tissue.mad",
             "lung.incr_from_total", "tissue.incr_from_total", "lung.mean", "tissue.mean", "lung.skew", "tissue.skew",
             "rnr", "rnr_mad", "rnr_incr_total", "sim_total", "sim_incr", "nps.f_mean", "nps.f_peak",
             "nps.nps_variance", "lung.below_-1024", "lung.above_300", "tissue.above_300", "lung.changed_by_floor",
             "tissue.changed_by_floor", "lung.deg_at_lower_bound", "lung.deg_at_upper_bound",
             "tissue.deg_at_upper_bound", "lung.orig_at_lower_bound", "lung.changed_by_window",
             "tissue.changed_by_window")
ERR_KEYS = ("lung.sd", "tissue.sd", "lung.mad", "tissue.mad", "lung.incr_from_total", "rnr", "rnr_mad", "sim_incr",
            "nps.f_mean", "nps.nps_variance")


def get(rec, key):
    x = rec
    for k in key.split("."):
        if not isinstance(x, dict) or x.get(k) is None:
            return float("nan")
        x = x[k]
    return float(x) if isinstance(x, (int, float)) else float("nan")


def err_pct(a, b):
    return 100.0 * (a / b - 1.0) if np.isfinite(a) and np.isfinite(b) and b != 0 else float("nan")


def boot_median(v, n=2000, seed=4):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    b = np.median(v[rng.integers(0, v.size, (n, v.size))], axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def q(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size == 0:
        return {"median": float("nan"), "p10": float("nan"), "p90": float("nan"), "n": 0}
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "n": int(v.size)}


def summarize(records, models, ref_model, with_ci=True):
    """records: list of {model: {stage: rec}}. Medians over scans / patients of every indicator, and of the per-scan
    errors (%) against ref_model at the same stage, with bootstrap CI of the median."""
    S = {}
    for m in models:
        S[m] = {}
        for st in STAGES:
            recs = [r[m][st] for r in records if m in r and st in r[m]]
            if not recs:
                continue
            d = {k: q([get(x, k) for x in recs]) for k in FLAT_KEYS}
            if ref_model and m != ref_model:
                for k in ERR_KEYS:
                    e = [err_pct(get(r[m][st], k), get(r[ref_model][st], k)) for r in records
                         if m in r and st in r[m] and ref_model in r and st in r[ref_model]]
                    d[f"err_vs_{ref_model}.{k}"] = {**q(e), **({"CI95": boot_median(e)} if with_ci else {})}
                    if k == "lung.sd":
                        ratio = [get(r[m][st], k) / get(r[ref_model][st], k) for r in records
                                 if m in r and st in r[m] and ref_model in r and st in r[ref_model]]
                        d[f"ratio_vs_{ref_model}.lung.sd"] = {**q(ratio), **({"CI95": boot_median(ratio)}
                                                                               if with_ci else {})}
            S[m][st] = d
    return S


def print_rnr_table(S, models, ref_model, title):
    print(f"\n{title}")
    print(f"  {'model':14s} " + " ".join(f"{'RNR ' + st:>9s}" for st in ("G", "F", "R", "D"))
          + "   " + " ".join(f"{'lung err ' + st:>12s}" for st in ("G", "F", "R", "D")))
    for m in models:
        if m not in S:
            continue
        rn = [S[m].get(st, {}).get("rnr", {}).get("median", float("nan")) for st in ("G", "F", "R", "D")]
        le = [S[m].get(st, {}).get(f"err_vs_{ref_model}.lung.sd", {}).get("median", float("nan"))
              for st in ("G", "F", "R", "D")]
        print(f"  {m:14s} " + " ".join(f"{x:9.3f}" for x in rn) + "   " + " ".join(f"{x:+11.1f}%" for x in le))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o
