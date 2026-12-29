#!/usr/bin/env python3
"""R6: sensitivity of the Mayo regional-noise results to the region-mask definition.

No detector. GPU for noise generation (~8 min, as F6/F7), CPU for the mask variants (~1 min per patient); ~1 h.

Rule fixed on 28 Dec 2026, before running; variants added on 29 Dec 2026, still before running
(supervisor review, point 7.1: lung [-950,-650] and [-900,-600] HU, soft tissue [-150,100] HU, lung erosion 2 px,
two representative combinations; ranking of M1-M5 and PIDA; deviations from the baseline).

Only the evaluation masks change. Simulator, seeds, gains and the 40 test patients are those of R5 / E2P.2 / F6-F7
(gains are read from r5_rezumat.json and e2p2_rezumat.json; nothing is recalibrated). The simulator's internal
mask (I0 estimation) is part of generation and is not changed.

Baseline (compare_with_mayo.masks): full-dose image smoothed with a 2-px Gaussian; tissue -150..150 HU eroded 4 px;
lung -950..-600 HU eroded 3 px; slices with > 400 px in the region; noise = SD of the added-noise image,
median over valid slices (of 48). Variants change one parameter at a time, plus combinations (see VARIANTE).

Primary output: error of the lung/tissue noise ratio (RNR) vs Mayo; it does not depend on the gain.
Secondary: tissue and lung errors with the fixed R5 / E2P.2 gains (as in Table 4).
Descriptive rule: the Table 4 conclusion is stable if, in EVERY variant,
  C1  median RNR error >= +10 % for M1 and for M2;
  C2  |median RNR error| <= 10 % for M3, M4 and M5;
  C3  min(M1, M2) - max(M3, M4) >= 10 percentage points.
All failing variants are reported; no variant is chosen after the run. CIs: patient bootstrap, 2000 replicates.
Also reported (descriptive): ranking of M1-M5 and PIDA_global by |median error|, and deviations from the baseline.
Stop checks: (1) the baseline reproduces compare_with_mayo.masks exactly; (2) baseline tissue and lung errors match
r5_pacienti.csv / e2p2_pacienti.csv within 0.01 pp for every patient and model.
Output: rezultate_mayo/r6_masti/{r6_rezumat.json, r6_pacienti.csv}

  python r6_mask_sensitivity.py --mayo $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest --limit 2  # test
  python r6_mask_sensitivity.py --mayo $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.stats import kendalltau

from revision_common import CONFIG_ZGOMOT, P2
from image_domain_models import MODELE, genereaza_m1_m4
import pida_dicaugment as P

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, P2)
from compare_with_mayo import DOSE_MAYO, load_patients, masks, merge_config, metrics, split_patients  # noqa: E402
from e3_calibrated_comparators import boot_median  # noqa: E402
from noise_simulator import NoiseSimulator, highpass, stable_seed  # noqa: E402

METODE = ("M5",) + tuple(MODELE) + ("PIDA_original", "PIDA_global", "PIDA_plaman")
ORDINE = ("M1", "M2", "M3", "M4", "M5", "PIDA_global")   # models ranked in each variant
TOL = 0.01   # percentage points
PRAG = 10.0  # % (rule C1-C3)

BAZA = {"neted": 2.0, "t_win": (-150.0, 150.0), "t_er": 4, "l_win": (-950.0, -600.0), "l_er": 3, "min_px": 400,
        "min_sect": 1, "corp3d": False, "plaman3d": False, "vase_px": 0, "grad_q": None}
# (name, description, overrides); names and descriptions are kept in Romanian, as in the result files.
VARIANTE = [
    ("baza", "definitia din R5 / E2P.2", {}),
    ("neted_1px", "netezire Gauss 1 px", {"neted": 1.0}),
    ("neted_3px", "netezire Gauss 3 px", {"neted": 3.0}),
    ("tesut_-100_100", "tesut -100..100 HU", {"t_win": (-100.0, 100.0)}),
    ("tesut_-150_100", "tesut -150..100 HU", {"t_win": (-150.0, 100.0)}),
    ("tesut_-200_200", "tesut -200..200 HU", {"t_win": (-200.0, 200.0)}),
    ("tesut_0_100", "tesut 0..100 HU (fara grasime)", {"t_win": (0.0, 100.0)}),
    ("tesut_eroz_2", "eroziune tesut 2 px", {"t_er": 2}),
    ("tesut_eroz_6", "eroziune tesut 6 px", {"t_er": 6}),
    ("tesut_eroz_8", "eroziune tesut 8 px", {"t_er": 8}),
    ("plaman_-950_-650", "plaman -950..-650 HU", {"l_win": (-950.0, -650.0)}),
    ("plaman_-900_-600", "plaman -900..-600 HU", {"l_win": (-900.0, -600.0)}),
    ("plaman_-900_-700", "plaman -900..-700 HU", {"l_win": (-900.0, -700.0)}),
    ("plaman_-950_-500", "plaman -950..-500 HU", {"l_win": (-950.0, -500.0)}),
    ("plaman_eroz_1", "eroziune plaman 1 px", {"l_er": 1}),
    ("plaman_eroz_2", "eroziune plaman 2 px", {"l_er": 2}),
    ("plaman_eroz_5", "eroziune plaman 5 px", {"l_er": 5}),
    ("plaman_eroz_8", "eroziune plaman 8 px", {"l_er": 8}),
    ("corp_3D", "masca corporala 3D, erodata 6 px", {"corp3d": True}),
    ("plaman_3D", "masca pulmonara 3D (componente conexe)", {"plaman3d": True}),
    ("fara_vase_2px", "fara pixelii la <= 2 px de > -600 HU", {"vase_px": 2}),
    ("gradient_P75", "gradient <= percentila 75", {"grad_q": 75}),
    ("gradient_P50", "gradient <= percentila 50", {"grad_q": 50}),
    ("min_px_200", "minim 200 px pe sectiune", {"min_px": 200}),
    ("min_px_1000", "minim 1000 px pe sectiune", {"min_px": 1000}),
    ("min_px_2000", "minim 2000 px pe sectiune", {"min_px": 2000}),
    ("min_sect_24", "minim 24 de sectiuni valide din 48", {"min_sect": 24}),
    ("combinat_A", "tesut -100..100 eroz. 2 + plaman -900..-600 eroz. 2",
     {"t_win": (-100.0, 100.0), "t_er": 2, "l_win": (-900.0, -600.0), "l_er": 2}),
    ("combinat_B", "tesut -150..100 eroz. 6 + plaman -950..-650 eroz. 5",
     {"t_win": (-150.0, 100.0), "t_er": 6, "l_win": (-950.0, -650.0), "l_er": 5}),
    ("strict", "corp 3D + plaman 3D + fara vase + gradient P75 + eroziune 6/5 + 1000 px + 24 sectiuni",
     {"corp3d": True, "plaman3d": True, "vase_px": 2, "grad_q": 75, "t_er": 6, "l_er": 5, "min_px": 1000,
      "min_sect": 24}),
]
CHEI = ("sigma_err_pct", "sigma_lung_err_pct", "rnr_err_pct")


# ------------------------------------------------------------------------------------------------ generation
def genereaza(p, sim, gain, g_pida, kerneluri):
    """Same generation as f6_f7_mayo_figures.py (= R5 and E2P.2): same seeds, same gains."""
    img, calib = p.ours(sim, DOSE_MAYO, stable_seed(p.pid, "validation"))
    D = {"M5": img - p.full}
    raw, _ = genereaza_m1_m4(sim, p.full, DOSE_MAYO, p.sinos, calib["I0"], p.sp[0], p.sp[1],
                             stable_seed(p.pid, "factorial"))
    for m in MODELE:
        D[m] = gain[m] * (sim._finish(p.full, raw[m]) - p.full)
    mo = lambda X: metrics(X, p.mk, p.sp[0], p.sp[1], corners=p.corners)  # noqa: E731
    m5 = mo(D["M5"])
    kname, _ = P.map_kernel(p.tags.get("kernel"))
    H, W = p.full.shape[1:]
    field = P.unit_field_2d(kerneluri, kname, (H, W), p.sp[0], p.sp[1], stable_seed(p.pid, "PIDA"))
    mu = mo(P.add_pida_zhw(np.zeros_like(p.full), field, 1000.0) / 1000.0)
    rs = np.random.RandomState(stable_seed(p.pid, "PIDA_mag") & 0xFFFFFFFF)
    mags = {"PIDA_original": float(rs.uniform(50, 150)), "PIDA_global": m5["sigma_tissue"] / mu["sigma_tissue"],
            "PIDA_plaman": m5["sigma_lung"] / mu["sigma_lung"]}
    for v, mg in mags.items():
        D[v] = P.add_pida_zhw(p.full, field, mg) - p.full
    D["PIDA_global"] = g_pida * D["PIDA_global"]
    p.sinos = None
    return D


# ------------------------------------------------------------------------------------------------ masks
def neteda(full, s):
    """As compare_with_mayo.masks: image minus its high-pass part (Gaussian, s px), in blocks of 16 slices."""
    t = torch.from_numpy(np.ascontiguousarray(full))
    return torch.cat([t[i: i + 16] - highpass(t[i: i + 16], s) for i in range(0, t.shape[0], 16)]).numpy()


def erodeaza(m, r):
    """Square erosion (2r+1), identical to simulator_zgomot.tissue_mask (max-pool on the complement)."""
    if r <= 0:
        return m
    x = torch.from_numpy(m.astype(np.float32)).unsqueeze(1)
    return (1.0 - F.max_pool2d(1.0 - x, 2 * r + 1, stride=1, padding=r)).squeeze(1).numpy() > 0.5


def dilata(m, r):
    x = torch.from_numpy(m.astype(np.float32)).unsqueeze(1)
    return F.max_pool2d(x, 2 * r + 1, stride=1, padding=r).squeeze(1).numpy() > 0.5


def fereastra(s, w):
    return (s >= w[0]) & (s <= w[1])


def corp_umplut(s):
    """Largest 3-D connected component of > -500 HU, holes (lungs) filled per slice."""
    lab, n = ndimage.label(s > -500.0)
    if n == 0:
        return np.zeros(s.shape, bool)
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    big = lab == int(sz.argmax())
    return np.stack([ndimage.binary_fill_holes(b) for b in big])


class Masti:
    """Masks of one patient for all variants; smoothing, body mask and gradient are computed once."""

    def __init__(self, full):
        self.full, self._s, self._corp, self._g = full, {}, {}, {}

    def s(self, k):
        if k not in self._s:
            self._s[k] = neteda(self.full, k)
        return self._s[k]

    def corp(self, k):
        if k not in self._corp:
            self._corp[k] = corp_umplut(self.s(k))
        return self._corp[k]

    def grad(self, k):
        if k not in self._g:
            gy, gx = np.gradient(self.s(k), axis=(1, 2))
            self._g[k] = np.hypot(gx, gy)
        return self._g[k]

    def regiuni(self, v):
        s = self.s(v["neted"])
        tissue = erodeaza(fereastra(s, v["t_win"]), v["t_er"])
        if v["plaman3d"]:
            cand = fereastra(s, v["l_win"]) & self.corp(v["neted"])
            lab, n = ndimage.label(cand)
            if n:
                sz = np.bincount(lab.ravel())
                sz[0] = 0
                keep = sz >= 0.1 * sz.max()
                keep[0] = False
                cand = keep[lab]
            lung = erodeaza(cand, v["l_er"])
        else:
            lung = erodeaza(fereastra(s, v["l_win"]), v["l_er"])
        if v["corp3d"]:
            core = erodeaza(self.corp(v["neted"]), 6)
            tissue, lung = tissue & core, lung & core
        if v["vase_px"]:
            lung = lung & ~dilata(self.full > -600.0, v["vase_px"])
        if v["grad_q"] is not None:
            g = self.grad(v["neted"])
            for R in (tissue, lung):
                for z in range(R.shape[0]):
                    if R[z].any():
                        R[z] &= g[z] <= np.percentile(g[z][R[z]], v["grad_q"])
        return tissue, lung


def sigma(D, R, min_px, min_sect):
    """As compare_with_mayo.metrics: median over valid slices of the SD inside the region."""
    v = [D[z][R[z]].std() for z in range(D.shape[0]) if R[z].sum() > min_px]
    return (float(np.median(v)) if len(v) >= max(1, min_sect) else float("nan")), len(v)


def read_csv(path):
    with open(path) as fh:
        return {r["patient"]: r for r in csv.DictReader(fh)}


def ordine(V, k):
    """Models of ORDINE sorted by |median error| for metric k (best first)."""
    return sorted(ORDINE, key=lambda m: abs(V["metode"][m][k]["mediana"]))


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mayo", required=True)
    ap.add_argument("--config", default=CONFIG_ZGOMOT)
    ap.add_argument("--kerneluri", default=os.path.join(HERE, "..", "..", "noise_models", "dicaugment_kernels"))
    ap.add_argument("--rez", default=os.path.join(P2, "rezultate_mayo"))
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(a.rez, "r6_masti")
    os.makedirs(out, exist_ok=True)
    r5 = json.load(open(os.path.join(a.rez, "r5_m1_m4", "r5_rezumat.json")))
    e2 = json.load(open(os.path.join(a.rez, "e2p2_pida", "e2p2_rezumat.json")))
    gain, g_pida = r5["castig_tesut"], e2["castig_PIDA_global"]
    csv_r5 = read_csv(os.path.join(a.rez, "r5_m1_m4", "r5_pacienti.csv"))
    csv_e2 = read_csv(os.path.join(a.rez, "e2p2_pida", "e2p2_pacienti.csv"))
    print(f"gains read: M1-M4 {gain}, PIDA_global {g_pida:.4f}; {len(VARIANTE)} variants", flush=True)

    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    _, _, valid_ids = split_patients(a.mayo)
    if a.limit:
        valid_ids = valid_ids[: a.limit]
    t0 = time.time()
    rows, maxdif = [], 0.0
    for i, p in enumerate(load_patients(a, valid_ids), 1):
        D = genereaza(p, sim, gain, g_pida, a.kerneluri)
        mk = Masti(p.full)
        for nume, _, over in VARIANTE:
            v = {**BAZA, **over}
            tissue, lung = mk.regiuni(v)
            if nume == "baza":
                ref_t, ref_l, _, _ = masks(p.full)
                if not (np.array_equal(tissue, ref_t) and np.array_equal(lung, ref_l)):
                    sys.exit(f"STOP: {p.pid}: baseline variant does not reproduce compare_with_mayo.masks")
            st_m, nt = sigma(p.D_mayo, tissue, v["min_px"], v["min_sect"])
            sl_m, nl = sigma(p.D_mayo, lung, v["min_px"], v["min_sect"])
            rnr_m = sl_m / st_m
            row = {"patient": p.pid, "varianta": nume, "n_sect_tesut": nt, "n_sect_plaman": nl,
                   "px_tesut_med": float(np.median(tissue.sum(axis=(1, 2)))),
                   "px_plaman_med": float(np.median(lung.sum(axis=(1, 2)))), "rnr_mayo": rnr_m}
            for m in METODE:
                st, _ = sigma(D[m], tissue, v["min_px"], v["min_sect"])
                sl, _ = sigma(D[m], lung, v["min_px"], v["min_sect"])
                row[f"{m}.sigma_err_pct"] = 100.0 * (st / st_m - 1.0)
                row[f"{m}.sigma_lung_err_pct"] = 100.0 * (sl / sl_m - 1.0)
                row[f"{m}.rnr_err_pct"] = 100.0 * ((sl / st) / rnr_m - 1.0)
                if nume == "baza":
                    src = csv_r5 if m in ("M5",) + tuple(MODELE) else csv_e2
                    for k in ("sigma_err_pct", "sigma_lung_err_pct"):
                        dif = row[f"{m}.{k}"] - float(src[p.pid][f"{m}.{k}"])
                        maxdif = max(maxdif, abs(dif))
                        if abs(dif) > TOL:
                            sys.exit(f"STOP: {p.pid} {m} {k}: {row[f'{m}.{k}']:.4f} here vs "
                                     f"{float(src[p.pid][f'{m}.{k}']):.4f} in table; generation differs from R5/E2P.2")
            rows.append(row)
        del D, mk
        b = next(r for r in rows if r["patient"] == p.pid and r["varianta"] == "baza")
        print(f"  [{i}/{len(valid_ids)}] {p.pid}: check OK | Mayo RNR {b['rnr_mayo']:.3f} | "
              f"RNR error M1 {b['M1.rnr_err_pct']:+.1f} %, M4 {b['M4.rnr_err_pct']:+.1f} % | "
              f"{time.time() - t0:.0f} s", flush=True)

    with open(os.path.join(out, "r6_pacienti.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    S = {"data_regulii": "28 dec 2026, variante adaugate 29 dec 2026 (inainte de rulare)",
         "n_pacienti": len(valid_ids), "baza": {k: list(x) if isinstance(x, tuple) else x for k, x in BAZA.items()},
         "castiguri": {**gain, "PIDA_global": g_pida}, "verificare_baza_max_dif_pp": maxdif,
         "regula": {"C1": "mediana eroare RNR >= +10 % pentru M1 si M2",
                    "C2": "|mediana eroare RNR| <= 10 % pentru M3, M4, M5",
                    "C3": "min(M1,M2) - max(M3,M4) >= 10 pp"}, "variante": {}}
    half = a.nz // 2
    for nume, descr, over in VARIANTE:
        R = [r for r in rows if r["varianta"] == nume]
        V = {"descriere": descr, "parametri": {k: list(x) if isinstance(x, tuple) else x for k, x in over.items()},
             "n_pacienti_valizi": int(sum(np.isfinite(r["rnr_mayo"]) for r in R)),
             # unstable estimate: fewer than half of the slices valid in one of the two regions
             "n_pacienti_instabili": int(sum(min(r["n_sect_tesut"], r["n_sect_plaman"]) < half for r in R)),
             "rnr_mayo_mediana": float(np.nanmedian([r["rnr_mayo"] for r in R])),
             "px_tesut_med": float(np.median([r["px_tesut_med"] for r in R])),
             "px_plaman_med": float(np.median([r["px_plaman_med"] for r in R])),
             "sect_tesut_med": float(np.median([r["n_sect_tesut"] for r in R])),
             "sect_plaman_med": float(np.median([r["n_sect_plaman"] for r in R])), "metode": {}}
        for m in METODE:
            V["metode"][m] = {k: {"mediana": float(np.nanmedian([r[f"{m}.{k}"] for r in R])),
                                  "IC95": boot_median([r[f"{m}.{k}"] for r in R])} for k in CHEI}
        med = {m: V["metode"][m]["rnr_err_pct"]["mediana"] for m in METODE}
        V["C1"] = bool(med["M1"] >= PRAG and med["M2"] >= PRAG)
        V["C2"] = bool(all(abs(med[m]) <= PRAG for m in ("M3", "M4", "M5")))
        V["C3"] = bool(min(med["M1"], med["M2"]) - max(med["M3"], med["M4"]) >= PRAG)
        S["variante"][nume] = V
    B = S["variante"]["baza"]
    for nume, V in S["variante"].items():
        V["delta_fata_de_baza_pp"] = {m: {k: V["metode"][m][k]["mediana"] - B["metode"][m][k]["mediana"]
                                          for k in CHEI} for m in METODE}
        for k, tag in (("rnr_err_pct", "rnr"), ("sigma_lung_err_pct", "plaman")):
            o, ob = ordine(V, k), ordine(B, k)
            V[f"ordine_{tag}"] = o
            V[f"aceeasi_ordine_{tag}_ca_baza"] = o == ob
            V[f"kendall_tau_{tag}"] = float(kendalltau([ob.index(m) for m in ORDINE],
                                                       [o.index(m) for m in ORDINE])[0])
    S["stabil_toate_variantele"] = bool(all(V["C1"] and V["C2"] and V["C3"] for V in S["variante"].values()))
    S["variante_care_pica"] = [n for n, V in S["variante"].items() if not (V["C1"] and V["C2"] and V["C3"])]
    S["variante_cu_alta_ordine_rnr"] = [n for n, V in S["variante"].items() if not V["aceeasi_ordine_rnr_ca_baza"]]
    S["interval_pe_variante"] = {m: {k: [min(V["metode"][m][k]["mediana"] for V in S["variante"].values()),
                                         max(V["metode"][m][k]["mediana"] for V in S["variante"].values())]
                                     for k in CHEI} for m in METODE}
    json.dump(S, open(os.path.join(out, "r6_rezumat.json"), "w"), indent=1)

    print(f"\nBaseline check: max difference {maxdif:.4f} pp (limit {TOL}). Median RNR error (%):")
    print(f"  {'variant':18s} {'n':>3s} {'uns':>3s} " + " ".join(f"{m[:9]:>9s}" for m in METODE)
          + "  C1  C2  C3  rank")
    for nume, V in S["variante"].items():
        print(f"  {nume:18s} {V['n_pacienti_valizi']:3d} {V['n_pacienti_instabili']:3d} " +
              " ".join(f"{V['metode'][m]['rnr_err_pct']['mediana']:+9.1f}" for m in METODE) + "  " +
              "  ".join("yes" if V[c] else " NO" for c in ("C1", "C2", "C3")) +
              ("  same" if V["aceeasi_ordine_rnr_ca_baza"] else "  DIFF"))
    print(f"\nStable in all variants: {'YES' if S['stabil_toate_variantele'] else 'NO'}"
          + (f" (failing: {', '.join(S['variante_care_pica'])})" if S["variante_care_pica"] else ""))
    print(f"DONE in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
