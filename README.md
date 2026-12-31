# RegionalNoise-LDCT

Code and result summaries for the article *Beyond Global Noise Matching: Regional Noise Magnitude in Low-Dose CT
Robustness Assessment of Lung Nodule Detection* (Andreea-Denisa Olaru, Stelian Spînu).

The study simulates reduced-exposure chest CT and measures the effect on a 3-D RetinaNet lung-nodule detector (LUNA16,
888 scans, 1186 nodules, 10 folds). The noise models are:
- **M5:** a projection-domain simulator;
- **M1–M4:** four image-domain models, white or NPS texture with global or local amplitude;
- **PIDA:** DICaugment NPS noise.

The models are compared on two things:
- their agreement with the Mayo reference at 10 % of the original exposure (projection-domain noise insertion);
- their effect on detection (CPM).

This repository contains:
- the code;
- the configurations;
- the 10-fold split;
- automated tests on digital phantoms;
- the result summaries behind the tables and figures of the paper.

It does **not** contain:
- CT images, or the TCIA clinical-data sheet with the Mayo lesion annotations;
- trained detector weights: the 10 fold models are not distributed; they can be retrained with the configuration,
  the split and the patches in `detector/`;
- the denoising experiments of a companion study.

## Repository layout

| Folder | Contents |
|---|---|
| `configs/` | Simulator configuration: defaults and the Mayo-calibrated configuration used in all experiments |
| `simulator/` | M5: 2-D fan-beam projection, log-domain noise insertion, bowtie, electronic noise, I0 estimated per slice from the image |
| `noise_models/` | M1–M4 (`image_domain_models.py`); PIDA reproduced from DICaugment 1.0.7 (`pida_dicaugment.py`) with its NPS kernels |
| `evaluation/` | FROC/CPM (reproduces the official LUNA16 evaluation); noise measurement |
| `detector/` | MONAI RetinaNet: patches to the MONAI detection tutorial, configurations, 10-fold split (`datasplit_v4/`) |
| `experiments/` | One folder per step of the study (see below) |
| `figures/` | Redraws Figs. 2 and 4–8 from `results/` |
| `tests/` | Tests on digital phantoms (no patient data) |
| `results/` | Archived JSON/CSV summaries used in the paper and out-of-fold detector predictions |
| `scripts/` | `run_on_free_gpu.sh`: runs a command on the GPU with the most free memory and retries if it fails |
| `supplementary/` | [Supplementary Material 1](supplementary/Supplementary_Material_1.pdf) (dated protocol, extended methods, all result tables) and [Supplementary Material 2](supplementary/Supplementary_Material_2.pdf) (CLAIM 2024 checklist) of the preprint; `make_esm1_tables.py` regenerates the result tables of Supplementary Material 1 from `results/` (`python supplementary/make_esm1_tables.py . esm1_tables.tex`) |

### Where each component is

| Component | File(s) |
|---|---|
| Simulator M5 | `simulator/noise_simulator.py` (`NoiseSimulator`); command line: `simulator/run_simulator.py` |
| Physical and geometric parameters | `configs/simulator_mayo_calibrated.json`; calibration in `experiments/02_mayo_validation/compare_with_mayo.py` |
| M1–M4 | `noise_models/image_domain_models.py` |
| PIDA | `noise_models/pida_dicaugment.py`; checked against the package in `experiments/09_factorial_and_pida/e2p1_dicaugment_audit.py` |
| Regional noise and NPS | `evaluation/noise_measurement.py`; Mayo region masks: `masks()` in `compare_with_mayo.py` |
| FROC / CPM | `evaluation/froc_luna16.py` |
| Factorial analysis | `experiments/09_factorial_and_pida/r3_factorial_luna16.py`, `r4_contrasts.py` |
| Bootstrap | scans, paired: `03_luna16_detection/compare_conditions.py`, `06_nodule_level/a7_strata_experiments.py`; patients: `08_checks/patient_bootstrap.py`, `09_factorial_and_pida/revision_common.py` |
| Seeds | `stable_seed()` / `stable()`: CRC32 of (scan UID, condition, realization), so every realization is reproducible; the seed of each experiment is listed in Supplementary Material 1, Table S5 |
| LUNA16 partitions | `detector/datasplit_v4/` (test fold k = official LUNA16 subset k); 888-scan selection in `results/predictions/step4/selections/` |
| Pre-specified rules | `experiments/07_control_experiments/PRESPECIFIED_RULES.md` and the docstrings of the scripts; see also [Protocol and chronology](#protocol-and-chronology) |

## Installation

Python 3.10 was used on the GPU cluster; the tests also run on Python 3.12 on CPU.

```bash
conda env create -f environment.yml && conda activate regionalnoise-ldct
# or: pip install -r requirements.txt
```

`requirements.txt` covers the simulator, the noise models, the evaluation and the figures. The detector needs, in
addition:
- the MONAI detection tutorial at the commit in `detector/tutorials_commit.txt`;
- the packages in `detector/requirements_freeze.txt`.

`detector/mdet_v4_setup.py` applies the patches in `detector/code/`.

The versions are those of the execution environment on the GPU cluster:
- `requirements.txt` gives the main packages;
- `detector/requirements_freeze.txt` is the `pip freeze` of the detector environment (MONAI development build
  `monai-weekly==1.7.dev2640`, PyTorch 2.14.1, NumPy 2.2.6).

## Quick start (no data needed)

```bash
python tests/test_image_domain_models.py      # M1-M4 and PIDA on a synthetic phantom, a few seconds on CPU
python tests/test_phantom.py --device cpu --out phantom_test_results   # simulator checks T0-T7, ~7 min on CPU
python figures/make_figures.py --lang en --out figs --only 2 4 5 6 7 8   # figures from results/
```

`test_phantom.py` is the digital-phantom example:
- it scans a chest and a water phantom directly at 50/25/10 % of the reference exposure;
- it inserts noise into the reference-exposure scan with the simulator;
- it checks the noise level, the NPS and the identity at the original exposure (f = 1) against pass criteria
  written before the first run.

Use `--device cuda` on a GPU. With `--reps 1 --n 256 --px 1.4` it takes about 1 min on CPU, and all checks still pass.

Expected results:
- `test_image_domain_models.py` ends with `TEST OK`;
- `test_phantom.py` reports PASS for T0–T7.

The noise realizations differ between CPU and GPU, because the PyTorch random generator depends on the device. The pass
criteria hold on both.

## Data

| Dataset | Use | Source |
|---|---|---|
| LUNA16 (888 scans) | detection | Zenodo, LUNA16 challenge; `experiments/03_luna16_detection/download_luna16.py` |
| Mayo LDCT-and-Projection-Data, chest (50 patients) | calibration (10) and validation (40) | TCIA; `experiments/02_mayo_validation/download_mayo.py` |

Set `NOISE_STUDY_HOME` to the data root (default `/data/noise_study`). The scripts expect:

```
$NOISE_STUDY_HOME/
  project/data/luna16_orig/               original LUNA16 CTs (.mhd + .raw)
  project/data/mayo_chest/                Mayo series (<PatientID>/full_dose, <PatientID>/low_dose)
  project/results/step3 ... step10        outputs of the detection experiments (one folder per condition)
  monai_det/                              MONAI tutorial, resampled volumes, trained_models_v4/model_luna16_fold<k>.pt
  luna16_eval/evalfix/annotations/        annotations.csv, annotations_excluded.csv
```

The Mayo analyses write next to their scripts (`results_mayo/`).

## Reproducing the paper

The detector is trained once and then frozen. Every condition below is run with the same 10 fold models.

| Experiment (Table S2) | Condition names | Script | Paper |
|---|---|---|---|
| Implementation tests | — | `tests/test_phantom.py` | Methods; Table S7 |
| Phantoms, 100 realizations | — | `01_phantoms/e4_phantom_monte_carlo.py`, `e4b_variability.py` | Fig. 2b; Tables S8, S9 |
| Mayo validation, M5 | — | `02_mayo_validation/compare_with_mayo.py`, `mayo_agreement_plots.py` | Table 2; Tables S10, S13 |
| Mayo validation, M1–M4 and PIDA | — | `02_mayo_validation/e3_calibrated_comparators.py`, `09_factorial_and_pida/r5_mayo_image_models.py`, `e2p2_mayo_pida.py`, `f6_f7_mayo_figures.py` | Table 2, Figs. 2a, 3, 4; Tables S11, S12 |
| Mask sensitivity, 30 configurations | — | `09_factorial_and_pida/r6_mask_sensitivity.py`; results in `02_mayo_validation/results_mayo/r6_masks/` | Sections 2.5, 3.1; Limitations; Table S14 |
| Exposure 50/25/10 % of the original acquired exposure | `dose_50`, `dose_25`, `dose_10` | `03_luna16_detection/generate_doses.py`, `detect.py`, `compare_conditions.py`; `04_dose_levels/run_dose_levels.py` | Fig. 5; Table S15 |
| Second realization; fixed exposure | `E1_sino_d10_s2`; `E9_sino_40mAs`, `E9_sino_20mAs` | `07_control_experiments/run_experiments.py` | Fig. 5 |
| Amplitude ±8 % | `E5_sino_d10_x092`, `E5_sino_d10_x108` | `07_control_experiments/run_e5_e2l.py` | Fig. 5 |
| Tissue matching (M1, M2) | `E2_white_d10`, `E2_nps_d10` | `run_experiments.py` | Table 4, Fig. 6 |
| Replication of tissue matching | `E2R_white_d10_s2`, `E2R_nps_d10_s2` | `run_experiments.py` | Table 4, Fig. 6; Table S20 |
| Lung matching | `E2L_white_d10`, `E2L_nps_d10` | `run_e5_e2l.py` | Table 4, Fig. 6; Table S20 |
| Local map, one realization (M4) | `E2V_nps_d10` | `run_e2v.py` | Table 4, Fig. 6 |
| Factorial M1–M4, two realizations | `Fa_*`, `Fb_*` (`M1_white_global`, `M2_nps_global`, `M3_white_map`, `M4_nps_map`) | `09_factorial_and_pida/r3_factorial_luna16.py`, `r4_contrasts.py` | Tables 4, 5, Fig. 6; Table S19 |
| Main effects of texture and of the local map | — | `09_factorial_and_pida/r7_main_effects.py` (same resamples as `r4_contrasts.py`) | Abstract, Table 5 (last two rows), Discussion |
| PIDA on LUNA16 | `PIDA_global_d10`, `PIDA_lung_d10` | `09_factorial_and_pida/e2p3_pida_luna16.py` | Table 4, Fig. 6 |
| FROC audit | — | `09_factorial_and_pida/r1_cpm_audit.py` | Fig. 7; Tables S16, S17 |
| −1024 HU floor audit | — | `r3_factorial_luna16.py --audit-ceiling`; ordinary SD before and after the floor, and the NPS checks of the Mayo curves: `09_factorial_and_pida/r8_clipping_nps_checks.py` | Section 3.1, Discussion; Table S24 |
| Scans with a floor below −1024 HU; main contrasts without them (added 30 Dec 2026, descriptive) | — | `09_factorial_and_pida/r13_floor_sensitivity.py`; results in `results/paper1/r13_floor/` | Supplementary Material 1, Section 2.1 |
| 150 HU stratum threshold | — | `09_factorial_and_pida/r2_hu_threshold.py` | Tables S21, S22 |
| Strata and nodules | — | `05_natural_noise/`, `06_nodule_level/` (A1–A9) | Fig. 8; Tables S18, S25–S28, S37 |
| Patient-level bootstrap | — | `08_checks/patient_bootstrap.py`, `audit_split.py` | Results; Table S23 |
| Share of the M2 − M5 difference recovered by the local map, 5000 patient resamples | — | `09_factorial_and_pida/r10_recovery_bootstrap.py` | Abstract, Section 3.4, Discussion; Table S29 |
| NPS shape metrics of the Mayo validation | — | `09_factorial_and_pida/r11_nps_shape_metrics.py` (reads `f7_curves.json` of `f6_f7_mayo_figures.py`) | Section 3.1; Table S30 |
| PIDA on scans with an exactly matched kernel | — | `09_factorial_and_pida/r12_pida_compatible_kernels.py` | Section 3.4; Table S31 |

Docstrings and comments written before 30 Dec 2026 call the Mayo validation table "Table 3"; it is Table 2 of the
article.

The three audits below were requested on 29 Dec 2026. Their protocols (scan selection, stop checks and the rule
for raising E-C2 to P0) were written in the docstrings before any run, and they are summarised in
`PRESPECIFIED_RULES.md`:

| Audit | Script | Output |
|---|---|---|
| E-C1: regional noise along the processing chain (generated noise, floor, int16, resampling, detector input), Mayo and LUNA16 | `09_factorial_and_pida/ec1_chain_mayo.py`, `ec1_chain_luna16.py`; shared code `ec1_common.py`; the Mayo noise fields come from `r9_mayo_floor.py`, which is not run on its own | `results_mayo/ec1_chain/`, `results/paper1/ec1_chain/`; article Table 3 (rows written by `supplementary/make_tab_stages.py`), Tables S32–S36; Fig. S1 by `figures/make_figure_s1.py` from the slice file that the LUNA16 script saves (not redistributed) |
| E-C2: the detector on M2, M4 and M5 without the early floor (priority set by the E-C1 rule, which did not trigger; results not yet reported) | `09_factorial_and_pida/ec2_common_clipping.py` | `results/paper1/ec2_convention/` |
| E-M1, stage A: audit of the Mayo chest lesion annotations (the TCIA sheet is passed with `--lesions`) | `09_factorial_and_pida/em1_mayo_annotation_audit.py` | `results_mayo/em1_audit/` |

### Recomputing Table 5 from the archived predictions

This needs no CT images, GPU or trained weights. Copy the archived predictions into the layout the scripts expect:

```bash
export NOISE_STUDY_HOME=$PWD/study_home
mkdir -p $NOISE_STUDY_HOME/project/results $NOISE_STUDY_HOME/luna16_eval/evalfix/annotations
cp -r results/predictions/* $NOISE_STUDY_HOME/project/results/
cp results/luna16_evaluation/*.csv $NOISE_STUDY_HOME/luna16_eval/evalfix/annotations/
python experiments/09_factorial_and_pida/r4_contrasts.py --bootstrap 2000   # --bootstrap 5 for a quick check
```

The estimates do not depend on the number of resamples; the confidence intervals do.

Each script documents in its docstring:
- its inputs and outputs;
- its run time;
- any rule fixed before running.

Long GPU runs can be started through `scripts/run_on_free_gpu.sh`. `08_checks/extract_numbers.py` collects every CPM
comparison into one table for checking against the manuscript.

## Protocol and chronology

- **Dated protocol:** Supplementary Material 1, Table S1, gives the chronology of the experiments and of the rules
  that governed them, with the status of each in the article. Analyses added after earlier results were known are
  labelled descriptive in the article (Table S2) and here.
- **Rules fixed before a run:** `experiments/07_control_experiments/PRESPECIFIED_RULES.md` and the docstrings of
  the scripts, each with its date.
- **Limits of this record:** this repository was created after most experiments, so its git history, or a release,
  shows the protocol only in the form published at that date. It does not prove retroactively that every decision
  preceded the experiments. The dates before this repository come from the authors' dated research journal and from
  the commit history of their private development repository, which the authors keep.

## Results folder

`results/` mirrors the experiment folders, for example `results/09_factorial_and_pida/results/paper1/r4_contrasts/`.
The figure scripts read it by default. To use your own outputs instead, set `NOISE_STUDY_RESULTS` to a folder with the
same layout.

It also contains:
- `predictions/step4/<condition>/detection/result_all.csv`: out-of-fold detector predictions for every condition
  above (one row per candidate: series UID, world coordinates, probability);
- `predictions/step5/`: DICOM metadata and the measured simulated noise per scan;
- `luna16_evaluation/`: the LUNA16 annotations used by the FROC evaluation.

The following are not included:
- **Fig. 3:** it shows a Mayo CT section, so it must be regenerated from the Mayo data with `f6_f7_mayo_figures.py`.
- **Denoising conditions (`D_*`):** these belong to a separate study. Their entries were removed from
  `06_nodule_level/results/a9/a9_threshold_internal.json`, `08_checks/results/bootstrap_patient.json` and
  `numbers_comparisons.csv`. A few scripts (`patient_bootstrap.py`, `a9_internal_threshold.py`) still list these
  conditions and skip them when their predictions are absent.

## Names in the code

The code was first written with Romanian names. After the runs, identifiers, JSON keys, command-line flags and file
and folder names were translated into English with a fixed word table, applied in the same way to the code and to the
archived results. Apart from names, comments, messages and the removed Romanian figure labels, the code is
token-for-token identical to the code that produced the results. The strings that set the random seeds (for example
`"pas3"`, `"selectie-pas3"`, `"E2alb"`) were kept, so every realization is reproduced exactly.

## Licences and data use

- **Code:** MIT (`LICENSE`).
- **DICaugment NPS kernels** in `noise_models/dicaugment_kernels/`: MIT (`LICENSE_DICaugment`).
- **Files derived from the MONAI tutorials** in `detector/code/`: Apache-2.0, as stated in their headers.
- **LUNA16 annotations and the predictions derived from LUNA16:** CC BY 4.0. Please cite the LUNA16 challenge and
  LIDC-IDRI.
- **Mayo data:** obtained from TCIA under its licence; not redistributed here. Please cite the dataset (McCollough C, et al.:
  Low Dose CT Image and Projection Data, Version 8, The Cancer Imaging Archive, 2020,
  https://doi.org/10.7937/9npb-2637). The collection was created with the support of grants EB017095 and EB017185 from
  the National Institute of Biomedical Imaging and Bioengineering (PI Cynthia McCollough), which did not fund this study.

## Citation

If you use this code, please cite it with the metadata in `CITATION.cff`, together with the article.
