#!/usr/bin/env python3
"""F6 + F7: images and curves on the Mayo reference, for all models. GPU, ~40-60 min.

Fixed 25 Dec 2026, BEFORE running. Not a new experiment: the same 40 test patients, the same generation as R5
(M5, M1-M4) and E2P.2 (PIDA original / global / lung), the same seeds and the same gains, READ from r5_rezumat.json
and e2p2_rezumat.json (no recalibration). Saved in addition to R5/E2P.2:
  F7  per patient and model (and the Mayo reference): radial NPS curve, centre-edge noise profile (5 rings), tissue
      and lung sigma, z-correlation of the added noise at lags 1-4 slices.
  F6  one axial slice (z = nz // 2) of one patient: full dose, Mayo 10 % reference, full dose + each model's noise,
      plus the tissue and lung masks. Patient chosen by a rule fixed now: Mayo lung/tissue ratio (RNR) closest to the
      median of the 40 (representative, not chosen visually).
Check fixed in advance (stop on failure): per patient, the lung noise error (%) of each model recomputed here must match
r5_pacienti.csv / e2p2_pacienti.csv within 0.01 percentage points.
Outputs: rezultate_mayo/f6_f7/{f7_curbe.json, f6_sectiune.npz, f6_f7_rezumat.json}

  python f6_f7_mayo_figures.py --mayo $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest [--limit 2]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from revision_common import CONFIG_ZGOMOT, P2
from image_domain_models import MODELE, genereaza_m1_m4
import pida_dicaugment as P

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, P2)
from compare_with_mayo import DOSE_MAYO, load_patients, merge_config, metrics, split_patients  # noqa: E402
from noise_simulator import NoiseSimulator, stable_seed  # noqa: E402

METODE = ("M5",) + tuple(MODELE) + ("PIDA_original", "PIDA_global", "PIDA_plaman")
TOL = 0.01   # puncte procentuale


def zcorr_lags(D, body, lags=(1, 2, 3, 4)):
    out = {}
    for k in lags:
        zc = []
        for z in range(D.shape[0] - k):
            b = body[z] & body[z + k]
            if b.sum() > 2000:
                zc.append(np.corrcoef(D[z][b], D[z + k][b])[0, 1])
        out[str(k)] = float(np.median(zc)) if zc else float("nan")
    return out


def read_csv(path):
    with open(path) as fh:
        return {r["patient"]: r for r in csv.DictReader(fh)}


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
    out = os.path.join(a.rez, "f6_f7")
    os.makedirs(out, exist_ok=True)
    r5 = json.load(open(os.path.join(a.rez, "r5_m1_m4", "r5_rezumat.json")))
    e2 = json.load(open(os.path.join(a.rez, "e2p2_pida", "e2p2_rezumat.json")))
    gain, g_pida = r5["castig_tesut"], e2["castig_PIDA_global"]
    csv_r5 = read_csv(os.path.join(a.rez, "r5_m1_m4", "r5_pacienti.csv"))
    csv_e2 = read_csv(os.path.join(a.rez, "e2p2_pida", "e2p2_pacienti.csv"))
    print(f"castiguri citite: M1-M4 {gain}, PIDA_global {g_pida:.4f}", flush=True)

    cfg = json.load(open(a.config))
    cfg.pop("_calibration_info", None)
    sim = NoiseSimulator(merge_config(cfg), device=a.device)
    _, _, valid_ids = split_patients(a.mayo)
    if a.limit:
        valid_ids = valid_ids[: a.limit]
    t0 = time.time()
    curbe, verif, slices = {}, [], {}
    for i, p in enumerate(load_patients(a, valid_ids), 1):
        img, calib = p.ours(sim, DOSE_MAYO, stable_seed(p.pid, "validation"))      # = R5 / E2P.2
        D = {"M5": img - p.full}
        raw, _ = genereaza_m1_m4(sim, p.full, DOSE_MAYO, p.sinos, calib["I0"], p.sp[0], p.sp[1],
                                 stable_seed(p.pid, "factorial"))
        for m in MODELE:
            D[m] = gain[m] * (sim._finish(p.full, raw[m]) - p.full)                # = R5
        mo = lambda X: metrics(X, p.mk, p.sp[0], p.sp[1], corners=p.corners)      # noqa: E731
        m5 = mo(D["M5"])
        kname, _ = P.map_kernel(p.tags.get("kernel"))
        H, W = p.full.shape[1:]
        field = P.unit_field_2d(a.kerneluri, kname, (H, W), p.sp[0], p.sp[1], stable_seed(p.pid, "PIDA"))
        mu = mo(P.add_pida_zhw(np.zeros_like(p.full), field, 1000.0) / 1000.0)
        rs = np.random.RandomState(stable_seed(p.pid, "PIDA_mag") & 0xFFFFFFFF)
        mags = {"PIDA_original": float(rs.uniform(50, 150)), "PIDA_global": m5["sigma_tissue"] / mu["sigma_tissue"],
                "PIDA_plaman": m5["sigma_lung"] / mu["sigma_lung"]}                 # = E2P.2
        for v, mg in mags.items():
            D[v] = P.add_pida_zhw(p.full, field, mg) - p.full
        D["PIDA_global"] = g_pida * D["PIDA_global"]
        p.sinos = None
        body = p.mk[2]
        rec = {"rnr_mayo": p.m_mayo["sigma_lung"] / p.m_mayo["sigma_tissue"]}
        for name, X in [("Mayo", p.D_mayo)] + [(m, D[m]) for m in METODE]:
            mm = p.m_mayo if name == "Mayo" else mo(X)
            rec[name] = {"nps_f": mm["nps_f"], "nps": mm["nps"], "radial_sigma": mm["radial_sigma"],
                         "sigma_tissue": mm["sigma_tissue"], "sigma_lung": mm["sigma_lung"],
                         "zcorr": zcorr_lags(X, body)}
            if name != "Mayo":
                err = 100.0 * (mm["sigma_lung"] / p.m_mayo["sigma_lung"] - 1.0)
                src = csv_r5 if name in ("M5",) + tuple(MODELE) else csv_e2
                ref = float(src[p.pid][f"{name}.sigma_lung_err_pct"])
                verif.append({"patient": p.pid, "model": name, "aici": err, "tabel": ref, "dif": err - ref})
        curbe[p.pid] = rec
        z = p.full.shape[0] // 2
        slices[p.pid] = {"full": p.full[z], "mayo10": p.full[z] + p.D_mayo[z], "tissue": p.mk[0][z], "lung": p.mk[1][z],
                         **{m: p.full[z] + D[m][z] for m in METODE}, "sp": np.array(p.sp[:2])}
        bad = [v for v in verif if v["patient"] == p.pid and abs(v["dif"]) > TOL]
        print(f"  [{i}/{len(valid_ids)}] {p.pid}: Mayo RNR {rec['rnr_mayo']:.3f} | check "
              f"{'OK' if not bad else 'DIFFERENT ' + str([(b['model'], round(b['dif'], 3)) for b in bad])}"
              f" | {time.time() - t0:.0f} s", flush=True)
        if bad:
            sys.exit("STOP: the generation does not reproduce R5/E2P.2; no figures are made from it.")

    med = float(np.median([c["rnr_mayo"] for c in curbe.values()]))
    pick = min(curbe, key=lambda k: abs(curbe[k]["rnr_mayo"] - med))
    np.savez_compressed(os.path.join(out, "f6_sectiune.npz"), **slices[pick])
    json.dump(curbe, open(os.path.join(out, "f7_curbe.json"), "w"))
    rez = {"n_pacienti": len(curbe), "metode": list(METODE), "castiguri": {**gain, "PIDA_global": g_pida},
           "f6_regula": "RNR Mayo cel mai apropiat de mediana celor 40", "f6_pacient": pick,
           "f6_rnr": curbe[pick]["rnr_mayo"], "rnr_mediana": med,
           "verificare_max_dif_pp": max(abs(v["dif"]) for v in verif), "verificare_n": len(verif)}
    json.dump(rez, open(os.path.join(out, "f6_f7_rezumat.json"), "w"), indent=1)
    print(f"\nF6: patient {pick} (RNR {curbe[pick]['rnr_mayo']:.3f}, median {med:.3f}); check: {len(verif)} values, "
          f"maximum difference {rez['verificare_max_dif_pp']:.4f} pp (tolerance {TOL})")
    print(f"DONE in {(time.time() - t0) / 60:.0f} min -> {out}")


if __name__ == "__main__":
    main()
