#!/usr/bin/env python3
"""Generate the result tables of Supplementary Material 1 (Online Resource 1) from the result files of the
public repository. No number is typed by hand: every cell is read from a JSON file, and the source file is printed
under each table.

Usage:  python make_esm1_tables.py <repository root> <output .tex>
"""
import json
import os
import sys

ROOT = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
RES = os.path.join(ROOT, "results")


def load(rel):
    with open(os.path.join(RES, rel), encoding="utf-8") as fh:
        return json.load(fh)


def tt(s):
    """Monospace text with LaTeX special characters escaped."""
    s = str(s).replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")
    return "\\texttt{" + s + "}"


def esc(s):
    return (str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace(">=", "$\\ge$")
            .replace("<=", "$\\le$").replace(">", "$>$").replace("<", "$<$"))


def n(x, d=4, sign=False):
    if x is None:
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def ci(c, d=4):
    return "[" + n(c[0], d) + "; " + n(c[1], d) + "]"


def yes(b):
    return "yes" if b else "no"


def pth(s):
    """File path in monospace that may break after a slash or an underscore."""
    return "\\texttt{" + s.replace("_", "\\_\\allowbreak{}").replace("/", "/\\allowbreak{}") + "}"


def source(*rel):
    return "\\par\\smallskip{\\scriptsize\\raggedright Source: " + "; ".join(pth("results/" + r) for r in rel) + ".\\par}\n"


# readable names of the LUNA16 conditions (code name kept in the tables for traceability)
COND = {
    "original": "Original scans",
    "dose_50": "M5, 50\\% of the original exposure", "dose_25": "M5, 25\\%", "dose_10": "M5, 10\\%",
    "E1_sino_d10_s2": "M5, 10\\%, second realization",
    "E2_white_d10": "M1, tissue-matched (initial)", "E2_nps_d10": "M2, tissue-matched (initial)",
    "E2R_white_d10_s2": "M1, replication", "E2R_nps_d10_s2": "M2, replication",
    "E2L_white_d10": "M1, lung-matched", "E2L_nps_d10": "M2, lung-matched",
    "E2V_nps_d10": "M4, one realization",
    "E5_sino_d10_x092": "M5, 10\\%, amplitude $\\times$0.92", "E5_sino_d10_x108": "M5, 10\\%, amplitude $\\times$1.08",
    "E9_sino_40mAs": "M5, 40\\,mAs", "E9_sino_20mAs": "M5, 20\\,mAs",
    "Fa_M1_white_global": "Factorial M1, realization 1", "Fa_M2_nps_global": "Factorial M2, realization 1",
    "Fa_M3_white_map": "Factorial M3, realization 1", "Fa_M4_nps_map": "Factorial M4, realization 1",
    "Fb_M1_white_global": "Factorial M1, realization 2", "Fb_M2_nps_global": "Factorial M2, realization 2",
    "Fb_M3_white_map": "Factorial M3, realization 2", "Fb_M4_nps_map": "Factorial M4, realization 2",
    "PIDA_global_d10": "PIDA, tissue-matched", "PIDA_lung_d10": "PIDA, lung-matched",
}


def cname(c):
    if c not in COND:
        raise KeyError("no readable name for condition " + c)
    return COND[c]


def pair_name(p):
    a, b = [x.strip() for x in p.split("->")]
    return cname(b) + " vs " + cname(a).replace("Original scans", "original")


T = []  # output chunks


def table(caption, label, colspec, header, rows, src, note=None, size="\\scriptsize"):
    T.append("{" + size + "\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{" + colspec + "}\n")
    T.append("\\caption{" + caption + "}\\label{" + label + "}\\\\\n\\toprule\n" + header + "\\\\\n\\midrule\n\\endfirsthead\n")
    T.append("\\toprule\n" + header + "\\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n")
    for r in rows:
        T.append(r if isinstance(r, str) else " & ".join(r) + " \\\\\n")
    T.append("\\end{longtable}}\n")
    if note:
        T.append("{\\scriptsize " + note + "}\n")
    T.append(source(*src) + "\\medskip\n\n")


def section(title):
    T.append("% " + "-" * 100 + "\n\\section{" + title + "}\n")


# ============================================================================================ configurations, seeds
section("Configurations and seeds")
with open(os.path.join(ROOT, "configs", "simulator_mayo_calibrated.json"), encoding="utf-8") as fh:
    cfg = json.load(fh)


def flat(o, pre=""):
    for k, v in o.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            yield from flat(v, pre + k + ".")
        else:
            yield pre + k, v


rows = []
for k, v in flat(cfg):
    if k == "filter.candidates":
        v = ", ".join(f"{a} {b}" for a, b in v)
    rows.append([tt(k), esc(json.dumps(v) if not isinstance(v, str) else v)])
ci_ = cfg["_calibration_info"]
table("Configuration of the simulator (M5) used in all experiments, after calibration on the 10 Mayo calibration patients",
      "tab:simconfig", "@{}l p{0.55\\linewidth}@{}", "Parameter & Value", rows, [],
      note="Calibration patients: " + ", ".join(ci_["patients"]) + f"; {ci_['slices_per_patient']} slices per patient, dose "
           + f"{ci_['dose']}; tissue-noise error of the chosen configuration on these patients: {n(ci_['chosen_row']['sigma_err_pct'], 2)}\\%.")
T[-1] = "\\par\\smallskip{\\scriptsize\\raggedright Source: " + pth("configs/simulator_mayo_calibrated.json") + ".\\par}\\medskip\n\n"
SEEDS = [
    ("Relative exposures 50/25/10\\% (M5)", "(UID, \\texttt{pas3}, $f$)"),
    ("Second realization at 10\\% (M5)", "(UID, \\texttt{E1s2}, 0.1)"),
    ("Tissue-matched M2 / M1, initial", "(UID, \\texttt{E2nps} / \\texttt{E2alb}, $f'$)"),
    ("Tissue-matched M2 / M1, replication", "(UID, \\texttt{E2nps\\_s2} / \\texttt{E2alb\\_s2}, $f'$)"),
    ("Lung-matched M2 / M1; amplitude test", "the noise of the initial comparison / of the 10\\% condition, rescaled"),
    ("Fixed exposure 40 / 20\\,mAs", "(UID, \\texttt{E9\\_40} / \\texttt{E9\\_20}, $f$)"),
    ("M4, one realization", "(UID, \\texttt{E2Vnps}, $f'$)"),
    ("Factorial M1--M4, realization 1 / 2", "(UID, \\texttt{FACT}, \\texttt{a} / \\texttt{b}), common to the four models"),
    ("PIDA, LUNA16", "(UID, \\texttt{PIDA})"),
    ("Mayo validation: M5 / M1--M4 (common field) / PIDA", "(patient, \\texttt{validation} / \\texttt{factorial} / \\texttt{PIDA})"),
    ("Mayo, first calibrated comparators (NPS / white)", "(patient, \\texttt{img} / \\texttt{white})"),
]
table("Seeds of the noise realizations. The seed is the CRC-32 checksum of the listed parts joined by a vertical bar, "
      "masked to 31 bits (\\texttt{stable\\_seed} in \\texttt{simulator/noise\\_simulator.py}); UID is the series instance UID",
      "tab:seeds", "@{}p{0.42\\linewidth} p{0.5\\linewidth}@{}", "Condition & Seed parts", [list(x) for x in SEEDS], [])
T[-1] = ("\\par\\smallskip{\\scriptsize\\raggedright Source: " + pth("simulator/noise_simulator.py") + ", " + pth("experiments/03_luna16_detection/generate_doses.py")
         + ", " + pth("experiments/07_control_experiments/run_experiments.py") + ", " + pth("experiments/07_control_experiments/run_e2v.py")
         + ", " + pth("experiments/09_factorial_and_pida/r3_factorial_luna16.py") + ", " + pth("experiments/09_factorial_and_pida/e2p3_pida_luna16.py")
         + ", " + pth("experiments/02_mayo_validation/compare_with_mayo.py") + ", " + pth("experiments/09_factorial_and_pida/r5_mayo_image_models.py") + ".\\par}\\medskip\n\n")
T.append("\\input{esm1_tab_detector}\n\n")

# ============================================================================================ implementation tests
tp = load("01_phantoms/results_test_phantom/results_test_phantom.json")
ph = tp["phantoms"]
section("Automated implementation tests")
T.append("The pass criteria of the tests below are written in the header of \\texttt{tests/test\\_phantom.py} and were "
         f"fixed before the test was run. Digital phantoms, true incident flux $I_0={tp['true_I0']:.0f}$, "
         f"{tp['reps']} realizations per exposure fraction.\n\n")
rows = []
v = tp["verdict"]
rows.append([ "T0", "Noise-free reconstruction, mean in a water ROI within $\\pm5$\\,HU of the truth",
              n(ph["water"]["T0_mean_hu_roi"], 3) + " vs " + n(ph["water"]["T0_truth_hu_roi"], 3) + " HU",
              yes(v["T0_fbp_water_mean_within_5HU"])])
for key, lab, crit in (("err_pct_inserted_calibrated", "T1", "Inserted noise, $I_0$ estimated from the image: $|$error$|\\le5\\%$"),
                       ("err_pct_inserted_known_I0", "T2", "Inserted noise with the true $I_0$: $|$error$|\\le5\\%$")):
    vals = [x for p in ("chest", "water") for x in ph[p][key].values()]
    rows.append([lab, crit, n(min(vals), 2) + " to " + n(max(vals), 2) + "\\%",
                 yes(v["T1_calibrated_within_5pct" if lab == "T1" else "T2_known_I0_within_5pct"])])
b = ph["chest"]["err_pct_variant_B"]; e = ph["chest"]["expected_variant_B_pct"]
rows.append(["T3", "Non-incremental variant of the initial plan: excess noise as predicted by $\\sqrt{1+f}$ (chest)",
             ", ".join(n(b[k], 1) + " (" + n(e[k], 1) + ")" for k in ("1.0", "0.5", "0.25", "0.1")) + "\\%", "reported"])
rows.append(["T4", "Radial NPS of inserted vs direct noise (water, 25\\%): correlation $\\ge0.98$, median frequency within 5\\%",
             "r = " + n(ph["water"]["T4_nps_correlation"], 4) + ", $f_{50}$ " + n(ph["water"]["T4_fmed_err_pct"], 2) + "\\%",
             yes(v["T4_nps_corr_ge_0.98_and_fmed_within_5pct"])])
rows.append(["T5", "At the original exposure ($f=1$) nothing is added", "max $|$difference$|$ " + n(ph["water"]["T5_full_dose_max_abs_diff_hu"], 1) + " HU",
             yes(v["T5_full_dose_returns_original"])])
rows.append(["T6", "Integral of the 2D NPS equals the pixel variance within 2\\%", "ratio " + n(ph["water"]["T6_nps_integral_over_variance"], 4),
             yes(v["T6_nps_integral_equals_variance_within_2pct"])])
et = ph["chest_electronic_tcm"]
vals = list(et["err_pct_log"].values()) + list(et["err_pct_counts"].values())
rows.append(["T7", f"Electronic noise (variance {et['electronic_noise_var']:.0f}) and angular modulation ({et['tcm_strength']}), "
             "log and count domains: $|$error$|\\le5\\%$",
             n(min(vals), 2) + " to " + n(max(vals), 2) + "\\% (quantum-only: " + n(et["err_pct_quantum_only_no_tcm"]["0.1"], 1) + "\\% at 10\\%)",
             yes(v["T7_electronic_noise_and_tcm_within_5pct_log_and_counts"])])
table("Implementation tests of the simulator on digital phantoms (T0--T7)", "tab:tests",
      "@{}l p{0.46\\linewidth} p{0.33\\linewidth} l@{}", "Test & Check (criterion) & Result & Passed", rows,
      ["01_phantoms/results_test_phantom/results_test_phantom.json"],
      note="A second functional test, \\texttt{tests/test\\_image\\_domain\\_models.py}, checks M1--M4 and PIDA on a phantom with "
           "lungs (equal soft-tissue noise; lung/tissue ratio of M3 and M4 below that of M1 and M2; common base field; identical "
           "PIDA slices). It verifies the code and is not a result of the study.")

# ============================================================================================ phantoms E4 / E4b
e4 = load("01_phantoms/results_e4/e4_summary.json")
section("Phantom study with 100 realizations (E4) and source of the realization variability (E4b)")
T.append(f"{e4['reps']} realizations per exposure fraction and phantom size; true $I_0={e4['true_I0']:.0f}$. The criterion fixed before running "
         "was a soft-tissue noise error of at most 5\\% in absolute value. Limit of the phantoms, as recorded in the result file: "
         + esc(e4["limit"]) + ".\n\n")
rows = []
for size, sd in e4["sizes"].items():
    for dk in ("dose_0.5", "dose_0.25", "dose_0.1"):
        s = sd[dk]["sim"]
        rows.append([size, dk.replace("dose_", ""), n(sd[dk]["sigma_direct_tissue_hu"], 2),
                     n(s["error_tissue_pct"], 2) + " " + ci(s["error_tissue_CI95"], 2),
                     n(s["error_lung_pct"], 2) + " " + ci(s["error_lung_CI95"], 2),
                     n(s["ratio_variability_vs_direct"], 2), n(s["nps2d_correlation"], 4)])
table("E4: error of the simulated noise relative to direct acquisition at the reduced exposure (mean over 100 "
      "realizations, 95\\% percentile bootstrap CI of the mean, 2000 resamples of the realizations)",
      "tab:e4", "@{}l l r l l r r@{}",
      "Phantom & Exposure & $\\sigma_\\text{direct}$ tissue (HU) & Tissue error (\\%) & Lung error (\\%) & SD ratio vs direct & 2D NPS corr.",
      rows, ["01_phantoms/results_e4/e4_summary.json"],
      note="Verdict stored in the file: soft-tissue criterion met in all cells: " + yes(e4["verdict"]["amplitude_tissue_le_5pct"])
           + "; noise-free control identical: " + yes(e4["verdict"]["control_without_noise_identical"]) + ".")
cz = e4["correlation_z"]
lags = [k for k in cz if k.startswith("lag_")]
T.append("Correlation along $z$ ($\\sigma_z=" + str(cz["sigma_z_slices"]) + "$ slices), expected vs measured (95\\% CI): "
         + "; ".join(k.replace("_", " ") + " " + n(cz[k]["expected"], 3) + " vs " + n(cz[k]["measured"], 3) + " " + ci(cz[k]["CI95"], 3)
                     for k in lags) + ".\n\n")
e4b = load("01_phantoms/results_e4b/e4b_summary.json")
rows = []
for size, sd in e4b["sizes"].items():
    est = sd["error_I0_estimated_pct"]
    for dk in ("dose_0.5", "dose_0.25", "dose_0.1"):
        t_ = sd[dk]["tissue"]
        rows.append([size, n(est["bias_pct"], 1) + " $\\pm$ " + n(est["sd_pct"], 1), dk.replace("dose_", ""),
                     n(t_["ratio_SD_sim_estimated_vs_direct"], 2) + " " + ci(t_["ratio_SD_sim_estimated_vs_direct_CI95"], 2),
                     n(t_["ratio_SD_sim_oracle_vs_direct"], 2) + " " + ci(t_["ratio_SD_sim_oracle_vs_direct_CI95"], 2),
                     n(t_["sim_estimated"]["bias_pct"], 2), n(t_["sim_oracle"]["bias_pct"], 2)])
crit = e4b["criterion"]
table("E4b: spread of the soft-tissue noise between realizations, relative to direct simulation, with $I_0$ estimated from "
      "each noisy realization or set to its true value", "tab:e4b", "@{}l l l l l r r@{}",
      "Phantom & $I_0$ error (\\%) & Exposure & SD ratio, $I_0$ estimated & SD ratio, true $I_0$ & Bias, est.\\ (\\%) & Bias, true (\\%)",
      rows, ["01_phantoms/results_e4b/e4b_summary.json"],
      note="Criterion fixed in the script header on 3 Dec 2026, before running (medium and large phantoms): met in "
           + str(sum(bool(x) for x in crit.values())) + " of " + str(len(crit)) + " cells; verdict: " + esc(e4b["verdict_hypothesis_I0"]) + ".")

# ============================================================================================ Mayo
section("Validation against the Mayo reference")
sp = load("02_mayo_validation/results_mayo/plots/summary_plots.json")
rows = []
for k, lab in (("agreement_noise_level_10pct", "Soft-tissue noise, 10\\%"), ("agreement_nps_fmean", "NPS mean frequency"),
               ("agreement_nps_fmed", "NPS median frequency")):
    a = sp[k]
    rows.append([lab, str(a["n"]), n(a["median_pct"], 2) + " " + ci(a["median_ci95_pct"], 2), n(a["bland_altman_bias_pct"], 2),
                 ci(a["bland_altman_loa95_pct"], 2), "$\\pm$" + n(a["tost_margin_pct"], 0), ci(a["tost_ci90_mean_pct"], 2),
                 yes(a["tost_equivalent"])])
table("M5 against the Mayo reference on the 40 validation patients: median error, Bland--Altman agreement and the "
      "two one-sided tests (TOST) against the margin fixed before validation", "tab:mayo_m5", "@{}l r l r l r l l@{}",
      "Quantity & $n$ & Median (\\%) [95\\% CI] & BA bias & BA limits (95\\%) & Margin & TOST 90\\% CI & Equivalent", rows,
      ["02_mayo_validation/results_mayo/plots/summary_plots.json"],
      note="Aggregate verdicts stored in the file: "
           + "; ".join(esc(k.split("_", 1)[1]) + ": " + yes(x) for k, x in sp["verdict"].items())
           + ". Median error at 50\\% and 25\\%: " + n(sp["noise_level_err_pct_median"]["0.5"], 1) + "\\% and "
           + n(sp["noise_level_err_pct_median"]["0.25"], 1) + "\\% (note in the file: " + esc(sp["note_50_25"]) + ").")

r5 = load("09_factorial_and_pida/results/r5_m1_m4/r5_summary.json")
pd = load("09_factorial_and_pida/results/e2p2_pida/e2p2_summary.json")
METRIC = {"sigma_err_pct": "Soft-tissue noise error (\\%)", "sigma_lung_err_pct": "Lung noise error (\\%)",
          "rnr": "Lung/tissue noise ratio (RNR)", "rnr_err_pct": "RNR error (\\%)", "fmed_err_pct": "NPS median frequency error (\\%)",
          "fmean_err_pct": "NPS mean frequency error (\\%)", "nps2d_corr": "2D NPS correlation", "profile_rms_pct": "Radial profile, RMS (\\%)",
          "edge_centre_err_pct": "Edge/centre noise ratio error (\\%)", "zcorr_diff": "Correlation along $z$, difference",
          "bias_diff_lung_hu": "Lung mean shift, difference (HU)", "rnme_pct": "Regional noise-magnitude error (\\%)"}
models = ["M5", "M1", "M2", "M3", "M4"]
rows = []
for mk in r5["methods"]["M5"]:
    rows.append([METRIC.get(mk, esc(mk))] + [n(r5["methods"][m][mk]["median"], 3) + " " + ci(r5["methods"][m][mk]["CI95"], 3) for m in models])
table("Mayo validation of M5 and of the image-domain models M1--M4 (median over 40 patients, 95\\% CI)", "tab:r5",
      "@{}p{0.2\\linewidth} l l l l l@{}", "Metric & M5 & M1 & M2 & M3 & M4", rows,
      ["09_factorial_and_pida/results/r5_m1_m4/r5_summary.json"], size="\\tiny",
      note="Soft-tissue gains fitted on the 10 calibration patients: " + ", ".join(m + " " + n(g, 4) for m, g in r5["gain_tissue"].items())
           + f". Median RNR of the reference: {n(r5['rnr_mayo_median'], 4)}.")
pm = ["PIDA_original", "PIDA_global", "PIDA_lung"]
rows = []
for mk in pd["methods"]["PIDA_global"]:
    rows.append([METRIC.get(mk, esc(mk))] + [n(pd["methods"][m][mk]["median"], 3) + " " + ci(pd["methods"][m][mk]["CI95"], 3) for m in pm])
table("Mayo validation of the public augmentation (PIDA): as published, matched in soft tissue and matched in the lung",
      "tab:pida", "@{}p{0.24\\linewidth} l l l@{}", "Metric & PIDA as published & PIDA, tissue-matched & PIDA, lung-matched", rows,
      ["09_factorial_and_pida/results/e2p2_pida/e2p2_summary.json"],
      note="Global gain fitted on the calibration patients: " + n(pd["gain_PIDA_global"], 4) + ". Kernels: " + esc(", ".join(pd["kernels"])) + ".")
rows = []
for src_, ms in ((r5, models), (pd, ["PIDA_original", "PIDA_global", "PIDA_lung"])):
    for m in ms:
        for reg in ("tissue", "lung"):
            ba = src_["bland_altman"][m][reg]
            rows.append([esc(m), reg, n(ba["bias_pct"], 2), ci(ba["loa95_pct"], 2), str(ba["n"]), n(100 * ba["in_10pct"], 1)])
table("Bland--Altman agreement of the noise level with the reference, per model and region", "tab:ba", "@{}l l r l r r@{}",
      "Model & Region & Bias (\\%) & 95\\% limits of agreement (\\%) & $n$ & Patients within $\\pm$10\\% (\\%)", rows,
      ["09_factorial_and_pida/results/r5_m1_m4/r5_summary.json", "09_factorial_and_pida/results/e2p2_pida/e2p2_summary.json"])

# R6
r6 = load("02_mayo_validation/results_mayo/r6_masks/r6_summary.json")
section("Sensitivity of the Mayo results to the region masks (30 configurations)")
T.append("Rule fixed " + esc(r6["rule_date"]) + ": " + "; ".join(k + ": " + esc(x) for k, x in r6["rule"].items())
         + f". Reference masks: soft tissue {r6['base']['t_win'][0]:.0f} to {r6['base']['t_win'][1]:.0f}\\,HU eroded by "
         f"{r6['base']['t_er']} pixels, lung {r6['base']['l_win'][0]:.0f} to {r6['base']['l_win'][1]:.0f}\\,HU eroded by "
         f"{r6['base']['l_er']} pixels, smoothing {r6['base']['smooth']:.0f} pixels, at least {r6['base']['min_px']} pixels per slice. "
         "The gains of the models are those of the reference configuration (maximum difference of the reference configuration "
         f"from the original analysis: {n(r6['check_base_max_diff_pp'], 1)} percentage points).\n\n")
rows = []
mo = ["M5", "M1", "M2", "M3", "M4", "PIDA_global"]
for vk, vv in r6["variants"].items():
    rows.append([esc(vv["description"])] + [n(vv["methods"][m]["rnr_err_pct"]["median"], 1) for m in mo]
                + ["".join("\\checkmark" if vv[c] else "$\\times$" for c in ("C1", "C2", "C3")), n(vv["kendall_tau_rnr"], 2),
                   str(vv["n_patients_valid"])])
table("Median RNR error (\\%) of each model under each mask configuration, the three criteria (C1, C2, C3) and Kendall's "
      "$\\tau$ of the model order relative to the reference configuration", "tab:r6", "@{}p{0.27\\linewidth} r r r r r r c r r@{}",
      "Configuration & M5 & M1 & M2 & M3 & M4 & PIDA & C1C2C3 & $\\tau$ & $n$", rows,
      ["02_mayo_validation/results_mayo/r6_masks/r6_summary.json", "02_mayo_validation/results_mayo/r6_masks/r6_patients.csv"],
      note="Configurations that fail at least one criterion: " + ", ".join(esc(r6["variants"][x]["description"]) for x in r6["variants_that_fail"])
           + ". Rule met in all configurations: " + yes(r6["stable_all_variants"]) + ". Ranges over the 30 configurations (median "
           "RNR error, \\%): " + "; ".join(esc(m) + " " + n(r6["interval_per_variants"][m]["rnr_err_pct"][0], 1) + " to "
                                           + n(r6["interval_per_variants"][m]["rnr_err_pct"][1], 1) for m in mo) + ".")

# ============================================================================================ FROC / CPM
au = load("09_factorial_and_pida/results/paper1/r1_audit_cpm/audit_cpm.json")
section("FROC and CPM of all LUNA16 conditions")
T.append("Sensitivity at the seven false-positive rates of the CPM, for all 26 conditions (888 scans, 1186 nodules). Note "
         "stored with the audit: " + esc(au["note"]) + ". An asterisk marks a point obtained by this extension.\n\n")
T.append("\\input{esm1_tab_dose}\n\n")
pts = ["0.125", "0.25", "0.5", "1", "2", "4", "8"]
rows = []
for c in au["conditions"]:
    cells = [n(c["sens@" + p], 3) + ("$^*$" if c["extrapolated@" + p] else "") for p in pts]
    rows.append([cname(c["condition"])] + cells + [n(c["CPM"], 4), n(c["CPM_4"], 4), n(c["FP_max_per_scan"], 2)])
table("Sensitivity at 1/8--8 false positives per scan, CPM, CPM restricted to 1/8--4 (CPM$_4$) and the largest false-positive "
      "rate reached", "tab:froc_all", "@{}p{0.25\\linewidth} r r r r r r r r r r@{}",
      "Condition & 1/8 & 1/4 & 1/2 & 1 & 2 & 4 & 8 & CPM & CPM$_4$ & FP$_\\text{max}$", rows,
      ["09_factorial_and_pida/results/paper1/r1_audit_cpm/audit_cpm.json",
       "09_factorial_and_pida/results/paper1/r1_audit_cpm/audit_conditions.csv"])
rows = []
for p, d in au["pairs"].items():
    rows.append([pair_name(p), n(d["delta_CPM"], 4) + " " + ci(d["CI95_CPM"]), n(d["delta_CPM_4"], 4) + " " + ci(d["CI95_CPM_4"]),
                 "no" if not d["conclusion_se_changes"] else "yes"])
table("The 12 main comparisons with the CPM and with CPM$_4$ (paired bootstrap over scans, "
      + str(au["bootstrap"]) + " replicates, 95\\% CI)", "tab:cpm4", "@{}p{0.36\\linewidth} l l l@{}",
      "Comparison & $\\Delta$CPM [95\\% CI] & $\\Delta$CPM$_4$ [95\\% CI] & Conclusion changes", rows,
      ["09_factorial_and_pida/results/paper1/r1_audit_cpm/audit_cpm.json"],
      note="Rule fixed on 20 Dec 2026, before the audit: if the sign or the conclusion (CI contains 0 or not) of any pair "
           "changed with CPM$_4$, the paper would report both metrics.")

# ============================================================================================ strata
section("Results by acquisition stratum")
a6 = load("06_nodule_level/results/a6/a6_strata.json")
rows = []
for grp, lab in (("kernel", "Kernel"), ("dose_target", "Target exposure"), ("noise_simulated", "Simulated noise")):
    for dk in ("dose_50", "dose_25", "dose_10"):
        for sk, sv in a6[grp][dk].items():
            if sk == "interaction":
                rows.append([lab, dk.replace("dose_", "") + "\\%", esc(sv["comparison"]), "", "",
                             n(sv["difference_delta"], 4) + " " + ci(sv["CI95"])])
            else:
                rows.append([lab, dk.replace("dose_", "") + "\\%", esc(sk), str(sv["n_scans"]), str(sv["n_nodules"]),
                             n(sv["delta_CPM"], 4) + " " + ci(sv["CI95"])])
table("Change in CPM relative to the original scans, by acquisition stratum, and the difference between strata (M5, relative "
      "exposures)", "tab:a6", "@{}l l l r r l@{}", "Stratification & Exposure & Stratum & Scans & Nodules & $\\Delta$CPM [95\\% CI]", rows,
      ["06_nodule_level/results/a6/a6_strata.json"], note="Note stored in the file: " + esc(a6["note"]) + ".")

r4 = load("09_factorial_and_pida/results/paper1/r4_contrasts/r4_contrasts.json")
rows = []
for st, sv in r4["factorial"].items():
    first = True
    for ck, cv in sv.items():
        if ck == "n_scans":
            continue
        pr = cv.get("per_realization", {})
        rows.append([(esc(st) + f" ({sv['n_scans']})") if first else "", esc(ck), n(cv["mean_realizations"], 4) + " " + ci(cv["CI95"]),
                     n(pr["a"]["estimate"], 4) + " " + ci(pr["a"]["CI95"]) if "a" in pr else "--",
                     n(pr["b"]["estimate"], 4) + " " + ci(pr["b"]["CI95"]) if "b" in pr else "--"])
        first = False
table("Factorial contrasts at 10\\% of the original exposure, by stratum: mean of the two realizations and each realization "
      "(paired bootstrap, 95\\% CI)", "tab:factorial_all", "@{}l l l l l@{}",
      "Stratum (scans) & Contrast & Mean of realizations & Realization 1 & Realization 2", rows,
      ["09_factorial_and_pida/results/paper1/r4_contrasts/r4_contrasts.json"], size="\\tiny",
      note="$C_k$ is the CPM of model M$k$; $A$: effect of the local map; $T$: effect of texture; $\\Gamma$: interaction. Rule fixed on 20 Dec "
           "2026, before the run: the primary contrast is $A_\\text{NPS}$ in the stratum of at most 150\\,HU.")
rows = [[esc(st), n(v["estimate"], 4) + " " + ci(v["CI95"])] for st, v in r4["E2L_minus_E2R"].items()]
table("Lung matching against the replication of tissue matching (M2, CPM difference, 95\\% CI). Unlike the direct contrast of "
      "the main text, this comparison also changes the noise realization", "tab:e2l_e2r", "@{}l l@{}", "Stratum & $\\Delta$CPM [95\\% CI]",
      rows, ["09_factorial_and_pida/results/paper1/r4_contrasts/r4_contrasts.json"])

r2 = load("09_factorial_and_pida/results/paper1/r2_threshold_hu/r2_threshold_hu.json")
T.append("\\input{esm1_tab_threshold}\n\n")
strata = list(r2["strata"])
pairs = list(r2["strata"][strata[0]]["pairs"])
rows = []
for p in pairs:
    rows.append([esc(p)] + [n(r2["strata"][s]["pairs"][p]["delta"], 4) for s in strata])
rows.append(["Scans"] + [str(r2["strata"][s]["n_scans"]) for s in strata])
table("CPM differences for every stratum threshold from 100 to 200\\,HU and on all scans (confidence intervals in the source "
      "file; bootstrap unit: " + esc(r2["unit_bootstrap"]) + ")", "tab:r2_all", "@{}p{0.3\\linewidth} " + "r " * len(strata) + "@{}",
      "Comparison & " + " & ".join(esc(s) for s in strata), rows,
      ["09_factorial_and_pida/results/paper1/r2_threshold_hu/r2_threshold_hu.json",
       "09_factorial_and_pida/results/paper1/r2_threshold_hu/r2_threshold_hu.csv"])

# ============================================================================================ bootstrap
bp = load("08_checks/results/bootstrap_patient.json")
section("Patient-level resampling")
rows = []
for p, d in bp["pairs"].items():
    rows.append([pair_name(p), n(d["delta_CPM"], 4), ci(d["CI95_scan"]), ci(d["CI95_patient"]), n(d["difference_ends_max"], 4),
                 yes(d["reproduce_published"])])
table(f"Confidence intervals with the scan ({bp['n_scans']} scans) and with the patient ({bp['n_clusters_patient']} clusters) as "
      f"resampling unit ({bp['bootstrap']} replicates)", "tab:boot", "@{}p{0.3\\linewidth} r l l r l@{}",
      "Comparison & $\\Delta$CPM & 95\\% CI, scan & 95\\% CI, patient & Max.\\ change of a limit & Reproduces the paper", rows,
      ["08_checks/results/bootstrap_patient.json"])

# ============================================================================================ clipping
ca = load("09_factorial_and_pida/results/paper1/r3_factorial/audit_ceiling_a_summary.json")
section("Audit of clipping at $-1024$\\,HU")
rows = []
for st, sv in ca.items():
    first = True
    for mk, mv in sv.items():
        if mk == "n":
            continue
        rows.append([(esc(st) + f" ({sv['n']})") if first else "", esc(mk.replace("_", ", ")), n(100 * mv["fraction_capped"], 2),
                     n(mv["mean_before"], 2), n(mv["mean_after"], 2), n(mv["sd_before"], 1), n(mv["sd_after"], 1),
                     n(mv["asym_after"], 3)])
        first = False
table("Noise added by M1--M5 at 10\\% of the original exposure before and after clipping at $-1024$\\,HU (realization 1): fraction of "
      "clipped voxels, mean and standard deviation of the added noise (HU) and asymmetry after clipping", "tab:clip",
      "@{}l l r r r r r r@{}", "Stratum (scans) & Model, region & Clipped (\\%) & Mean before & Mean after & SD before & SD after & Asymmetry",
      rows, ["09_factorial_and_pida/results/paper1/r3_factorial/audit_ceiling_a_summary.json",
             "09_factorial_and_pida/results/paper1/r3_factorial/audit_ceiling_a.json"], size="\\tiny")

# ============================================================================================ operational, nodules
section("Operating threshold and nodule-level results")
th = load("06_nodule_level/results/a3_threshold_per_fold/thresholds.json")
rows = []
for k, d in th["details_per_fold"].items():
    rows.append([k, str(d["n_scans"]), str(d["n_nodules"]), str(d["n_fp_candidates"]), n(d["threshold"], 4), n(d["sens_at_threshold"], 3),
                 n(d["sens_at_0.4263"], 3), n(d["fp_per_scan_at_0.4263"], 2)])
table("Operating thresholds chosen on the internal validation set of each fold (criterion: " + esc(th["criterion"]) + ")",
      "tab:thr_fold", "@{}r r r r r r r r@{}",
      "Fold & Scans & Nodules & FP cand. & Threshold & Sens.\\ at threshold & Sens.\\ at 0.4263 & FP/scan at 0.4263", rows,
      ["06_nodule_level/results/a3_threshold_per_fold/thresholds.json"],
      note="Common threshold pooled over the internal validation sets: " + n(th["internal_pooled"], 4)
           + "; threshold used in the first analyses (1 false positive per scan on the test scans): " + n(th["historical_chosen_per_test"], 4) + ".")
a9 = load("06_nodule_level/results/a9/a9_threshold_internal.json")
rows = []
for p, d in a9["pairs"].items():
    for tk, tl in (("internal_pooled", n(a9["thresholds"]["internal_pooled"], 4)), ("fix", n(a9["thresholds"]["fix"], 4))):
        x = d[tk]
        rows.append([pair_name(p) if tk == "internal_pooled" else "", tl, n(x["sens_A"], 4), n(x["sens_B"], 4), n(x["fp_scan_A"], 3),
                     n(x["fp_scan_B"], 3), str(x["kept"]), str(x["lost"]), str(x["recovered"]), str(x["missed_both"])])
table("Nodule fate at the two operating thresholds (A: first condition, B: second condition of each comparison)", "tab:a9",
      "@{}p{0.27\\linewidth} r r r r r r r r r@{}",
      "Comparison & Threshold & Sens.\\ A & Sens.\\ B & FP/scan A & FP/scan B & Kept & Lost & Recov. & Missed in both", rows,
      ["06_nodule_level/results/a9/a9_threshold_internal.json"], size="\\tiny",
      note="Nodules lost at 10\\% in realization 1, in realization 2 and in both (threshold " + n(a9["thresholds"]["internal_pooled"], 4) + "): "
           + ", ".join(str(a9["core_reproducible_10"]["internal_pooled"][k]) for k in ("lost_realization_1", "lost_realization_2", "lost_in_both"))
           + "; at " + n(a9["thresholds"]["fix"], 4) + ": "
           + ", ".join(str(a9["core_reproducible_10"]["fix"][k]) for k in ("lost_realization_1", "lost_realization_2", "lost_in_both")) + ".")
rows = []
for pk, pv in r4["operational"]["internal_pooled"].items():
    pf = r4["operational"]["per_fold"][pk]
    pname, st = [x.strip() for x in pk.split("|")]
    rows.append([pair_name(pname), esc(st)] + [str(pv[k]) for k in ("kept", "lost", "recovered")] + [n(pv["FP_per_scan_B"], 3)]
                + [str(pf[k]) for k in ("kept", "lost", "recovered")] + [n(pf["FP_per_scan_B"], 3)])
table("Operational analysis of the factorial design: nodule fate relative to M5 with the common threshold and with the "
      "per-fold thresholds", "tab:oper", "@{}p{0.28\\linewidth} l r r r r r r r r@{}",
      "Comparison & Stratum & \\multicolumn{4}{c}{Common threshold} & \\multicolumn{4}{c}{Per-fold thresholds}\\\\ & & Kept & Lost & Recov. & FP/scan & Kept & Lost & Recov. & FP/scan",
      rows, ["09_factorial_and_pida/results/paper1/r4_contrasts/r4_contrasts.json"], size="\\tiny",
      note="Rule fixed on 20 Dec 2026, before the run. FP/scan refers to the image-domain model of each comparison.")
a2 = load("06_nodule_level/results/a2/a2_subgroups.json")
rows = []
for sg, sv in a2["results"].items():
    d = sv["dose_10"]
    rows.append([esc(sg), str(d["n_nodules"]), n(d["sens_original_internal_pooled"], 3), n(d["sens_internal_pooled"], 3),
                 n(d["delta_sens_internal_pooled"], 3) + " [" + n(d["delta_sens_internal_pooled_ci_lo"], 3) + "; "
                 + n(d["delta_sens_internal_pooled_ci_hi"], 3) + "]", str(d["lost_internal_pooled"]), str(d["recovered_internal_pooled"])])
table("Nodule subgroups at 10\\% of the original exposure (M5, common threshold " + n(a9["thresholds"]["internal_pooled"], 4)
      + "): sensitivity, its change (95\\% CI), lost and recovered nodules", "tab:a2", "@{}l r r r l r r@{}",
      "Subgroup & Nodules & Sens.\\ original & Sens.\\ 10\\% & $\\Delta$ sensitivity & Lost & Recovered", rows,
      ["06_nodule_level/results/a2/a2_subgroups.json", "06_nodule_level/results/a2/a2_subgroups.csv"],
      note="The same file contains the results at 50\\% and 25\\%, at the per-fold thresholds and at 0.4263.")

# ============================================================================================ subsequent analyses
section("Descriptive analyses added on 29 Dec 2026")
T.append("These analyses were requested after the review of the preprint draft and have no decision rule; they use "
         "results that already existed (predictions and Mayo NPS curves) and do not change any pre-specified result.\n\n")
r10 = load("09_factorial_and_pida/results/paper1/r10_recovery/r10_recovery.json")
rows = []
for st, sv in r10["strata"].items():
    first = True
    for key, lab in (("R_mean", "$R$, mean of the realizations"), ("R_average_of_ratios", "$R$, average of the two ratios"),
                     ("R_a", "$R$, realization 1"), ("R_b", "$R$, realization 2"),
                     ("M2-M5_mean", "M2 $-$ M5, mean"), ("A_NPS_mean", "$A_\\text{NPS}$, mean"),
                     ("M4-M5_a", "M4 $-$ M5, realization 1"), ("M4-M5_b", "M4 $-$ M5, realization 2"),
                     ("M4-M5_mean", "M4 $-$ M5, mean"), ("M4single-M5a", "M4, one realization (other field) $-$ M5")):
        v = sv[key]
        rows.append([(esc(st) + f" ({sv['n_scans']})") if first else "", lab, n(v["estimate"], 4), ci(v["CI95"]),
                     ci(v["p0.5_p99.5"])])
        first = False
    dm = sv["denominator_mean"]
    rows.append(["", "Denominator $C_5-C_2$, mean: replicates $\\le0$ / $<$" + n(r10["small_denominator"], 3) + " / minimum",
                 str(dm["n_le_0"]) + " / " + str(dm["n_below_small"]) + " / " + n(dm["min"], 4), "", ""])
table(f"Fraction of the difference M2 $-$ M5 recovered by the local map, $R=(C_4-C_2)/(C_5-C_2)$, at 10\\% of the original "
      f"exposure ({r10['bootstrap']} paired resamples of the {r10['unit']}s, seed {r10['seed']}; the whole FROC curve is "
      "recomputed in each)", "tab:r10", "@{}l p{0.36\\linewidth} r l l@{}",
      "Stratum (scans) & Quantity & Estimate & 95\\% CI & 99\\% range", rows,
      ["09_factorial_and_pida/results/paper1/r10_recovery/r10_recovery.json"], size="\\tiny",
      note="$R$ is the fraction of an observed discrepancy recovered by one intervention, not a causal share. Replicates with a "
           "small denominator are counted, not removed. The run of M4 with one realization used a random field different "
           "from those of the factorial design.")

r11 = load("09_factorial_and_pida/results/paper1/r11_nps/r11_nps.json")
MET = [("radial_corr", "Correlation of the radial NPS", 3), ("variance_ratio", "NPS integral, model / reference", 3),
       ("peak_ratio_abs", "Peak, absolute NPS, model / reference", 3), ("peak_ratio_norm", "Peak, normalized NPS, model / reference", 3),
       ("peak_f_diff", "Peak frequency, model $-$ reference (mm$^{-1}$)", 3), ("mean_f_err_pct", "Mean frequency error (\\%)", 2),
       ("wasserstein_mm-1", "Wasserstein distance (mm$^{-1}$)", 4), ("total_variation", "Total variation distance", 3)]
for b in r11["bands_mm-1"]:
    bl = f"{b[0]:g}--" + (f"{b[1]:g}" if b[1] is not None else "end")
    MET.append((f"band_power_err_pct[{bl.replace('--', '-')}]", f"Band {bl} mm$^{{-1}}$, power error (\\%)", 1))
    MET.append((f"band_share_diff_pp[{bl.replace('--', '-')}]", f"Band {bl} mm$^{{-1}}$, share difference (p.p.)", 2))
MET.append(("tissue_sd_ratio", "SD in the soft-tissue mask, model / reference", 3))
mods = list(r11["models"])
rows = []
for k, lab, d in MET:
    rows.append([lab] + [n(r11["models"][m][k]["median"], d) + " [" + n(r11["models"][m][k]["p10"], d) + "; "
                         + n(r11["models"][m][k]["p90"], d) + "]" for m in mods])
table(f"NPS shape metrics of the Mayo validation against the reference: median over {r11['n_patients']} patients "
      "[10th; 90th percentiles], from the radial NPS of the $64\\times64$ regions inside the body, "
      f"{r11['n_bins']} common bins up to {r11['f_last_bin']:g}\\,mm$^{{-1}}$", "tab:r11",
      "@{}p{0.2\\linewidth} " + " ".join(["l"] * len(mods)) + "@{}",
      "Metric & " + " & ".join(esc(m.replace("_global", " global")) for m in mods), rows,
      ["09_factorial_and_pida/results/paper1/r11_nps/r11_nps.json"], size="\\tiny",
      note="Power error: absolute NPS in the band, model / reference $-1$; share difference: share of the band in the "
           "normalized NPS (weights $\\mathrm{NPS}(f)\\,2\\pi f$), model $-$ reference. The NPS regions are not the "
           "soft-tissue mask of the noise error; the SD ratio in that mask is given for reference only.")

r12 = load("09_factorial_and_pida/results/paper1/r12_pida_kernels/r12_pida_kernels.json")
rows = []
for st, sv in r12["strata"].items():
    first = True
    for ck, cv in sv.items():
        if ck in ("n_scans", "n_nodules"):
            continue
        rows.append([(esc(st) + f" ({sv['n_scans']} scans, {sv['n_nodules']} nodules)") if first else "", esc(ck),
                     n(cv["estimate"], 4) + " " + ci(cv["CI95"])])
        first = False
fb = ", ".join(f"{esc(k)} {v}" for k, v in r12["fallback_dicom_kernels"].items())
table(f"PIDA restricted to the {r12['n_exact']} scans whose DICOM kernel has an exact equivalent in DICaugment, and on all "
      f"scans (CPM difference from M5 at 10\\%; {r12['bootstrap']} paired resamples of the {r12['unit']}s, seed {r12['seed']})",
      "tab:r12", "@{}p{0.34\\linewidth} l l@{}", "Scans & Comparison & $\\Delta$CPM [95\\% CI]", rows,
      ["09_factorial_and_pida/results/paper1/r12_pida_kernels/r12_pida_kernels.json"], size="\\tiny",
      note=f"{r12['n_standard_fallback']} scans received the \\texttt{{standard}} kernel (DICOM kernels: {fb}); by stratum: "
           + ", ".join(f"{esc(k)} {v}" for k, v in r12["n_fallback_by_stratum"].items()) + ".")

# ============================================================================================ processing chain (E-C1)
section("Noise along the processing chain (E-C1)")
T.append("Stages: G, noise as generated; F, after the $-1024$\\,HU floor (none for PIDA); R, after the detector resampling; "
         "D, detector input, after the $[-1024, 300]$\\,HU window (HU equivalents). Storage as 16-bit integers, measured between F "
         "and R, is in the source files. RNR: ratio of lung to soft-tissue noise. SD (HU): ordinary standard deviation of the added noise, median over patients or scans. The errors compare each model with the reference "
         "at the same stage: the ordinary standard deviation (SD) in the lung and in soft tissue, and the robust estimator of the "
         "simulator (MAD) in soft tissue. Clipped: lung voxels changed by the floor (F) or by the window (D).\n\n")


def chain_rows(S, models, ref):
    out = []
    for m in models:
        for s in "GFRD":
            d = S[m][s]

            def g_(k, dec, sign=False):
                v = d.get(k)
                return "--" if v is None or v.get("median") is None else n(v["median"], dec, sign)

            def e_(k):
                v = d.get(f"err_vs_{ref}." + k)
                if m == ref or v is None or v.get("median") is None:
                    return "--"
                return n(v["median"], 1, True) + (" " + ci(v["CI95"], 1) if v.get("CI95") else "")

            c = d.get({"F": "lung.changed_by_floor", "D": "lung.changed_by_window"}.get(s, ""))
            c = "--" if c is None or c.get("median") is None else n(100 * c["median"], 1)
            out.append([{"PIDA_global": "Global PIDA", "REF10": "Reference"}.get(m, m) if s == "G" else "", s, g_("rnr", 3), g_("lung.sd", 1), g_("tissue.sd", 1),
                        e_("lung.sd"), e_("tissue.sd"), e_("tissue.mad"), g_("lung.mean", 1, True), g_("lung.skew", 2, True), c])
    return out


H = ("Model & Stage & RNR & Lung SD (HU) & Tissue SD (HU) & Lung SD error (\\%) & Tissue SD error (\\%) & Tissue MAD error (\\%) & Lung mean (HU) & "
     "Lung skewness & Clipped (\\%)")
CS = ("@{}l l r *{2}{>{\\raggedleft\\arraybackslash}p{0.95cm}} l l l "
      "*{3}{>{\\raggedleft\\arraybackslash}p{0.95cm}}@{}")
ec = load("02_mayo_validation/results_mayo/ec1_chain/ec1_mayo_summary.json")
table(f"Noise along the processing chain on the {ec['n_patients']} Mayo validation patients (median [95\\% CI]); errors against the "
      "projection-noise-insertion reference", "tab:ec1mayo", CS, H,
      chain_rows(ec["summary"], ["REF10", "M5", "M1", "M2", "M3", "M4", "PIDA_global"], "REF10"),
      ["02_mayo_validation/results_mayo/ec1_chain/ec1_mayo_summary.json"], size="\\tiny",
      note="The reference is available only as distributed, so its stages G and F are the same image.")
el = load("09_factorial_and_pida/results/paper1/ec1_chain/ec1_luna_summary.json")
for gk, gname, lab in (("<=150", "simulated noise $\\le150$\\,HU", "le"), (">150", "simulated noise $>150$\\,HU", "gt"),
                       ("BONE", "BONE kernel", "bone"), ("other", "other kernels", "other")):
    table(f"Noise along the processing chain on LUNA16, {gname} ({el['groups'][gk]['n']} of the {el['n_scans']} scans of the audit; "
          "median [95\\% CI]); errors against the simulator (M5)", "tab:ec1" + lab, CS, H,
          chain_rows(el["groups"][gk]["summary"], ["M5", "M1", "M2", "M3", "M4", "PIDA_global"], "M5"),
          ["09_factorial_and_pida/results/paper1/ec1_chain/ec1_luna_summary.json"], size="\\tiny")

# ============================================================================================ natural noise
nn = load("05_natural_noise/results/dose_natural_v2.json")
section("Observational analysis of natural noise")
rows = []
for mk, mv in nn["models"].items():
    for k, v in mv.items():
        val = v.get("OR_at_doubling_noise", v.get("ratio_OR", v.get("change_logit_score_at_doubling_noise", v.get("difference"))))
        c = v.get("CI95", v.get("CI95_bootstrap_pooled"))
        rows.append([esc(mk) if k == list(mv)[0] else "", esc(k), n(val, 3) + " " + ci(c, 3)])
table(f"Association between the noise of a scan and the detection of its nodules ({nn['n_nodules']} nodules, {nn['n_scans']} scans "
      f"with nodules; {nn['bootstrap']} bootstrap replicates): odds ratio for a doubling of the noise, or change in the logit of "
      "the score", "tab:natural", "@{}l l l@{}", "Outcome & Model & Estimate [95\\% CI]", rows,
      ["05_natural_noise/results/dose_natural_v2.json"],
      note="Adjusted models include kernel, manufacturer and slice thickness. Noise of the simulated scans: " + esc(nn["source_noise_simulated"])
           + ". Interpretation stored in the file: " + esc(nn["interpretation"]) + ".")

with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("% Generated by make_esm1_tables.py from the result files of the repository. Do not edit by hand.\n")
    fh.write("".join(T))
print("written", OUT, sum(1 for x in T if "\\begin{longtable}" in x), "tables")
