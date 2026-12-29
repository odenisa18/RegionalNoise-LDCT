#!/usr/bin/env python3
"""E4: digital-phantom check with >= 100 independent Monte Carlo realizations. Tests T0-T7 (test_phantom.py) unchanged.

Design:
  - 3 body sizes (chest phantom scaled 0.8 / 1.0 / 1.2);
  - 3, 4 and 5 mm nodules of KNOWN contrast: solid (0 HU) in the left lung, subsolid (-500 HU) in the right,
    on a -850 HU lung;
  - for each realization k: DIRECT acquisition at each dose (the truth) and a full-dose scan from which the simulator
    calibrates its own I0 and inserts noise for dose f; the image-domain comparators (NPS, white) start from the same scan.
Reported per size and dose (mean over realizations + bootstrap 95% CI): tissue and lung noise error vs direct,
lung/tissue ratio, mean bias, between-realization SD, radial and 2-D NPS, in-plane autocorrelation, nodule contrast
and CNR, a noise-free control (insertion at 100% dose returns the same image) and the z-correlation.
Limit: homogeneous lung (-850 HU), no parenchymal texture or vessels; CNR is not extrapolated to patients.
Criterion (as T1): |mean tissue amplitude error| <= 5 %. Outputs: <out>/e4_rezumat.json, e4_fantome.png.

  python e4_phantom_monte_carlo.py --reps 100 --out rezultate_e4      # GPU, ~20-40 min
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from noise_simulator import SIMULATOR_VERSION, NoiseSimulator, _gauss_kernel, hu_to_mu, nps_rois

FRACS = [0.5, 0.25, 0.1]
SIZES = {"mic": (0.8, 0.7), "mediu": (1.0, 0.7), "mare": (1.2, 0.8)}  # phantom scale, pixel (mm)
NODULES_MM = [3.0, 4.0, 5.0]
NODULE_HU = {"solid": 0.0, "subsolid": -500.0}
LUNG_HU = -850.0
METHODS = ("sim", "nps", "white")


def chest(n, px, s):
    c = (np.arange(n) - (n - 1) / 2.0) * px
    Y, X = np.meshgrid(c, c, indexing="ij")
    hu = np.full((n, n), -1000.0, dtype=np.float32)
    body = (X / (160 * s)) ** 2 + (Y / (115 * s)) ** 2 <= 1
    hu[body] = 40.0
    lungs = ((np.abs(X) - 75 * s) / (45 * s)) ** 2 + (Y / (75 * s)) ** 2 <= 1
    hu[lungs] = LUNG_HU
    hu[X ** 2 + (Y - 85 * s) ** 2 <= (15 * s) ** 2] = 400.0
    nod, near = [], np.zeros_like(body)
    for kind, xc in (("solid", 75 * s), ("subsolid", -75 * s)):
        for d, yy in zip(NODULES_MM, (-35 * s, 0.0, 35 * s)):
            r2 = (X - xc) ** 2 + (Y - yy) ** 2
            hu[r2 <= (d / 2) ** 2] = NODULE_HU[kind]
            core = r2 <= max(d / 2 - px, px) ** 2
            ring = (r2 >= (d / 2 + 2) ** 2) & (r2 <= (d / 2 + 6) ** 2) & lungs
            nod.append((kind, d, core, ring))
            near |= r2 <= (d / 2 + 8) ** 2
    return hu, body & ~lungs, lungs & ~near, nod


def erode(mask, r):
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    m = 1 - torch.nn.functional.max_pool2d(1 - m, 2 * r + 1, stride=1, padding=r)
    return m[0, 0].numpy() > 0.5


def ci_mean(v, n=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def acf(D, mask, dy, dx):
    """Noise autocorrelation at lag (dy, dx), mean over realizations, inside the mask."""
    H, W = mask.shape
    m = mask[: H - dy, : W - dx] & mask[dy:, dx:]
    out = [np.corrcoef(d[: H - dy, : W - dx][m], d[dy:, dx:][m])[0, 1] for d in D[: min(len(D), 30)]]
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rezultate_e4")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--i0", type=float, default=2e5)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--z-sigma", type=float, default=0.624, help="z-correlation used in production (slices)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    sim = NoiseSimulator(device=dev)
    fb, n, R = sim.fb, a.n, a.reps
    mu_w = sim.cfg["mu_water_per_mm"]
    to_hu = lambda m: m * sim.hu_per_mu - 1000.0  # noqa: E731
    res = {"version": SIMULATOR_VERSION, "reps": R, "true_I0": a.i0, "nodule_hu": NODULE_HU, "lung_hu": LUNG_HU,
           "limita": "plaman omogen, fara textura/vase: CNR nu se extrapoleaza la pacienti", "sizes": {}}
    t_all = time.time()

    for sname, (scale, px) in SIZES.items():
        t0 = time.time()
        truth, tis, lung, nods = chest(n, px, scale)
        tis, lung = erode(tis, 6), erode(lung, 3)
        p_clean = fb.forward(hu_to_mu(torch.from_numpy(truth).to(dev)[None], mu_w), px, px)
        clean = to_hu(fb.fbp(p_clean, n, n, px, px))[0].cpu().numpy()
        flux0 = a.i0 * fb.bowtie[None, :]

        def acquire(frac, seed):
            g = torch.Generator(device=dev)
            g.manual_seed(seed)
            lam = flux0 * frac * torch.exp(-p_clean[0])
            cnt = torch.poisson(lam, generator=g).clamp_min(1.0)
            return to_hu(fb.fbp(-torch.log(cnt / (flux0 * frac))[None], n, n, px, px))[0].cpu().numpy()

        def nodule_stats(imgs):
            """imgs (R,n,n) imagini complete -> {eticheta: (contrast[R], cnr[R])}"""
            out = {}
            for kind, d, core, ring in nods:
                con = imgs[:, core].mean(1) - imgs[:, ring].mean(1)
                out[f"{kind}_{d:g}mm"] = (con, con / imgs[:, ring].std(1))
            return out

        rec = {k: {f: [] for f in FRACS} for k in ("direct",) + METHODS}
        ctrl_maxdiff, ctrl_imgs, orig_imgs = [], [], []
        for k in range(R):
            orig = acquire(1.0, 10_000 + k)
            sinos, calib = sim.project_volume(orig[None], px, px, log=lambda *_: None)
            same = sim.add_noise(orig[None], sinos, calib["I0"], 1.0, px, px, seed=1)[0]  # noise-free control
            ctrl_maxdiff.append(float(np.abs(same - orig).max()))
            if k < 30:
                ctrl_imgs.append(same)
                orig_imgs.append(orig)
            for f in FRACS:
                rec["direct"][f].append(acquire(f, 20_000 + 1000 * int(f * 100) + k) - clean)
                rec["sim"][f].append(sim.add_noise(orig[None], sinos, calib["I0"], f, px, px, seed=30_000 + k)[0] - clean)
                rec["nps"][f].append(sim.add_noise_image_domain(orig[None], f, px, px, 40_000 + k, "nps")[0] - clean)
                rec["white"][f].append(sim.add_noise_image_domain(orig[None], f, px, px, 50_000 + k, "white")[0] - clean)
        no = nodule_stats(np.stack(orig_imgs))
        nc = nodule_stats(np.stack(ctrl_imgs))
        out = {"scale": scale, "px_mm": px, "control_fara_zgomot": {
            "dif_max_hu": float(max(ctrl_maxdiff)),
            "contrast_identic": bool(all(np.allclose(no[k][0], nc[k][0]) for k in no)),
            "cnr_identic": bool(all(np.allclose(no[k][1], nc[k][1]) for k in no))}}
        for f in FRACS:
            D = {m: np.stack(rec[m][f]) for m in rec}  # (R,n,n), noise = image - noise-free reconstruction
            st = {m: D[m][:, tis].std(axis=1) for m in D}
            sl = {m: D[m][:, lung].std(axis=1) for m in D}
            bt = {m: D[m][:, tis].mean(axis=1) for m in D}
            bl = {m: D[m][:, lung].mean(axis=1) for m in D}
            ref_t, ref_l = st["direct"].mean(), sl["direct"].mean()
            m3 = np.repeat(tis[None], R, axis=0)
            rd = nps_rois(D["direct"], m3, px, roi=32, step=16)
            nod_d = nodule_stats(D["direct"] + clean[None])
            r = {"sigma_direct_tesut_hu": float(ref_t), "sigma_direct_plaman_hu": float(ref_l),
                 "raport_plaman_tesut_direct": float(np.mean(sl["direct"] / st["direct"])),
                 "bias_direct_tesut_hu": float(bt["direct"].mean()), "bias_direct_plaman_hu": float(bl["direct"].mean()),
                 "sd_sigma_intre_realizari_direct_hu": float(st["direct"].std(ddof=1)),
                 "acf_1px_direct": acf(D["direct"], tis, 0, 1), "acf_2px_direct": acf(D["direct"], tis, 0, 2),
                 "nps_rois": rd["n_rois"]}
            for m in METHODS:
                et, el = 100 * (st[m] / ref_t - 1), 100 * (sl[m] / ref_l - 1)
                ratio = sl[m] / st[m]
                x = {"eroare_tesut_pct": float(et.mean()), "eroare_tesut_IC95": ci_mean(et),
                     "eroare_plaman_pct": float(el.mean()), "eroare_plaman_IC95": ci_mean(el),
                     "raport_plaman_tesut": float(ratio.mean()), "raport_plaman_tesut_IC95": ci_mean(ratio),
                     "raport_fata_de_adevar_pct": float(100 * (ratio.mean() / r["raport_plaman_tesut_direct"] - 1)),
                     "bias_tesut_hu": float(bt[m].mean()), "bias_tesut_IC95": ci_mean(bt[m]),
                     "bias_plaman_hu": float(bl[m].mean()), "bias_plaman_IC95": ci_mean(bl[m]),
                     "sd_sigma_intre_realizari_hu": float(st[m].std(ddof=1)),
                     "raport_variabilitate_fata_de_direct": float(st[m].std(ddof=1) / st["direct"].std(ddof=1)),
                     "acf_1px": acf(D[m], tis, 0, 1), "acf_2px": acf(D[m], tis, 0, 2)}
                if rd["n_rois"]:
                    rm = nps_rois(D[m], m3, px, roi=32, step=16, corners=rd["corners"])
                    ok = np.isfinite(rd["nps"]) & np.isfinite(rm["nps"])
                    x.update({"nps_corelatie": float(np.corrcoef(rd["nps"][ok], rm["nps"][ok])[0, 1]),
                              "nps2d_corelatie": float(np.corrcoef(rd["nps2d"].ravel(), rm["nps2d"].ravel())[0, 1]),
                              "nps_fmed_err_pct": float(100 * (rm["f_med"] / rd["f_med"] - 1)),
                              "nps_fmean_err_pct": float(100 * (rm["f_mean"] / rd["f_mean"] - 1))})
                nod_m = nodule_stats(D[m] + clean[None])
                x["noduli"] = {}
                for lab in nod_d:
                    cd, nd = nod_d[lab]
                    cm, nm = nod_m[lab]
                    x["noduli"][lab] = {
                        "contrast_direct_hu": float(cd.mean()), "contrast_hu": float(cm.mean()),
                        "contrast_eroare_pct": float(100 * (cm.mean() / cd.mean() - 1)),
                        "cnr_direct": float(nd.mean()), "cnr_direct_IC95": ci_mean(nd),
                        "cnr": float(nm.mean()), "cnr_IC95": ci_mean(nm),
                        "cnr_eroare_pct": float(100 * (nm.mean() / nd.mean() - 1))}
                r[m] = x
            out[f"doza_{f:g}"] = r
        res["sizes"][sname] = out
        c = out["control_fara_zgomot"]
        print(f"== phantom {sname} ({R} realizations, {time.time() - t0:.0f} s) | noise-free control: max diff "
              f"{c['dif_max_hu']:g} HU, contrast identic {c['contrast_identic']}, CNR identic {c['cnr_identic']}",
              flush=True)
        for f in FRACS:
            r = out[f"doza_{f:g}"]
            s = r["sim"]
            print(f"   dose {f:g}: tissue sim {s['eroare_tesut_pct']:+.2f}% {np.round(s['eroare_tesut_IC95'], 2).tolist()} | "
                  f"lung sim {s['eroare_plaman_pct']:+.2f}%, NPS {r['nps']['eroare_plaman_pct']:+.2f}%, white "
                  f"{r['white']['eroare_plaman_pct']:+.2f}% | NPS2D sim {s.get('nps2d_corelatie', float('nan')):.3f} | "
                  f"variab. sim/direct {s['raport_variabilitate_fata_de_direct']:.2f} | CNR sim: "
                  + ", ".join(f"{k} {v['cnr_eroare_pct']:+.1f}%" for k, v in s["noduli"].items()), flush=True)

    # main results are saved before the z test (kept if it fails)
    json.dump(res, open(os.path.join(a.out, "e4_rezumat.json"), "w"), indent=1)
    # z-correlation: stack of 16 identical slices, noise inserted with the production sigma_z. The stack is noise-free,
    # so I0 is NOT calibrated from the image (it would give 0): projection only, with known I0.
    sim_z = NoiseSimulator({"z_noise_sigma_slices": a.z_sigma}, device=dev)
    truth, tis, _, _ = chest(n, 0.7, 1.0)
    tis_e = erode(tis, 6)
    stack = np.repeat(truth[None], 16, axis=0)
    sinos = sim_z.forward_volume(stack, 0.7, 0.7, log=lambda *_: None)
    kz = _gauss_kernel(a.z_sigma, "cpu").numpy()
    zres = {"sigma_z_sectiuni": a.z_sigma}
    meas = {L: [] for L in (1, 2, 3)}
    for k in range(min(R, 20)):
        Dz = sim_z.add_noise(stack, sinos, np.full(16, a.i0), 0.1, 0.7, 0.7, seed=60_000 + k) - stack
        for L in meas:
            meas[L] += [np.corrcoef(Dz[z][tis_e], Dz[z + L][tis_e])[0, 1] for z in range(16 - L)]
    for L in meas:
        exp = float((kz[:-L] * kz[L:]).sum() / (kz ** 2).sum()) if L < len(kz) else 0.0
        zres[f"decalaj_{L}"] = {"asteptata": exp, "masurata": float(np.mean(meas[L])), "IC95": ci_mean(meas[L])}
    res["corelatie_z"] = zres
    crit = all(abs(res["sizes"][s][f"doza_{f:g}"]["sim"]["eroare_tesut_pct"]) <= 5 for s in SIZES for f in FRACS)
    ctrl = all(res["sizes"][s]["control_fara_zgomot"]["dif_max_hu"] == 0.0 for s in SIZES)
    res["verdict"] = {"amplitudine_tesut_le_5pct": bool(crit), "control_fara_zgomot_identic": bool(ctrl)}
    json.dump(res, open(os.path.join(a.out, "e4_rezumat.json"), "w"), indent=1)
    print("\nz-correlation: " + ", ".join(f"lag {L}: expected {zres[f'decalaj_{L}']['asteptata']:.3f}, measured "
                                       f"{zres[f'decalaj_{L}']['masurata']:.3f}" for L in (1, 2, 3)))
    print(f"amplitude criterion |error| <= 5 %: {'YES' if crit else 'NO'} | noise-free control identical: "
          f"{'YES' if ctrl else 'NO'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        x = np.arange(len(FRACS))
        cols = dict(zip(SIZES, ("#2a78d6", "#1baf7a", "#eb6834")))
        for j, sname in enumerate(SIZES):
            v = [res["sizes"][sname][f"doza_{f:g}"]["sim"] for f in FRACS]
            ax[0].errorbar(x + 0.1 * (j - 1), [r["eroare_tesut_pct"] for r in v],
                           yerr=[[r["eroare_tesut_pct"] - r["eroare_tesut_IC95"][0] for r in v],
                                 [r["eroare_tesut_IC95"][1] - r["eroare_tesut_pct"] for r in v]],
                           fmt="o", color=cols[sname], capsize=3, label=f"phantom {sname}")
            for m, ls in (("sim", "-"), ("nps", ":"), ("white", "--")):
                ax[1].plot(x + 0.1 * (j - 1), [res["sizes"][sname][f"doza_{f:g}"][m]["eroare_plaman_pct"] for f in FRACS],
                           ls=ls, marker="o", color=cols[sname], label=f"{sname} {m}" if j == 1 else None)
            sm = [res["sizes"][sname][f"doza_{f:g}"]["sim"]["noduli"]["solid_3mm"]["cnr_eroare_pct"] for f in FRACS]
            ax[2].plot(x + 0.1 * (j - 1), sm, marker="o", color=cols[sname], label=f"{sname}, solid 3 mm")
        for a_ in ax:
            a_.axhline(0, color="#a3a29e", lw=1)
            a_.set_xticks(x, [f"{int(f * 100)} %" for f in FRACS])
            a_.spines[["top", "right"]].set_visible(False)
        ax[0].axhspan(-5, 5, color="#e4e3df", zorder=0)
        ax[0].set(ylabel="tissue noise error (%), 95 % CI", title=f"Simulator vs direct acquisition ({R} realizations)")
        ax[1].set(ylabel="lung noise error (%)", title="Lung: simulator (—), NPS (··), white (--)")
        ax[2].set(ylabel="CNR error (%)", title="CNR of the 3 mm solid nodule, simulator")
        for a_ in ax:
            a_.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "e4_fantome.png"), dpi=150)
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {e})")
    print(f"DONE in {(time.time() - t_all) / 60:.0f} min -> {a.out}")


if __name__ == "__main__":
    main()
