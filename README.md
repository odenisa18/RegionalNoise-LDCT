# RegionalNoise-LDCT

Code and result summaries for the article *Beyond Global Noise Matching: Regional Noise Magnitude in Low-Dose CT
Robustness Assessment of Lung Nodule Detection* (Andreea-Denisa Olaru, Stelian Spînu).

The study simulates reduced-dose chest CT and measures the effect on a 3-D RetinaNet lung-nodule detector (LUNA16,
888 scans, 1186 nodules, 10 folds). The noise models are:
- **M5:** a projection-domain simulator;
- **M1–M4:** four image-domain models, white or NPS texture with global or local amplitude;
- **PIDA:** DICaugment NPS noise.

The models are compared on two things:
- their agreement with the Mayo low-dose reference;
- their effect on detection (CPM).

This repository contains:
- the code;
- the configurations;
- the 10-fold split;
- automated tests on digital phantoms;
- the result summaries behind the tables and figures of the paper.

It does **not** contain:
- CT images;
- trained detector weights;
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
| Seeds | `stable_seed()` / `stable()`: CRC32 of (scan UID, condition, realization), so every realization is reproducible |
| LUNA16 partitions | `detector/datasplit_v4/` (test fold k = official LUNA16 subset k); 888-scan selection in `results/predictions/pas4/selectii/` |
| Pre-specified rules | `experiments/07_control_experiments/PRESPECIFIED_RULES.md` and the docstrings of the scripts |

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

## Quick start (no data needed)

```bash
python tests/test_image_domain_models.py      # M1-M4 and PIDA on a synthetic phantom, a few seconds on CPU
python tests/test_phantom.py --device cpu --out phantom_test_results   # simulator checks T0-T7, ~7 min on CPU
python figures/make_figures.py --lang en --out figs --only 2 4 5 6 7 8   # figures from results/
```

`test_phantom.py` is the digital-phantom example:
- it scans a chest and a water phantom directly at 50/25/10 % dose;
- it inserts noise into the full-dose scan with the simulator;
- it checks the noise level, the NPS and the full-dose identity against pass criteria written before the first run.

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
  articol_zgomot/date/luna16_orig/        original LUNA16 CTs (.mhd + .raw)
  articol_zgomot/date/mayo_chest/         Mayo series (<PatientID>/full_dose, <PatientID>/low_dose)
  articol_zgomot/rezultate/pas3 ... pas9  outputs of the detection experiments (one folder per condition)
  monai_det/                              MONAI tutorial, resampled volumes, trained_models_v4/model_luna16_fold<k>.pt
  luna16_eval/evalfix/annotations/        annotations.csv, annotations_excluded.csv
```

The Mayo analyses write next to their scripts (`rezultate_mayo/`).

## Reproducing the paper

The detector is trained once and then frozen. Every condition below is run with the same 10 fold models.

| Experiment (Table 2) | Condition names | Script | Paper |
|---|---|---|---|
| Implementation tests | — | `tests/test_phantom.py` | Methods |
| Phantoms, 100 realizations | — | `01_phantoms/e4_phantom_monte_carlo.py`, `e4b_variability.py` | Fig. 2b |
| Mayo validation, M5 | — | `02_mayo_validation/compare_with_mayo.py`, `mayo_agreement_plots.py` | Table 4 |
| Mayo validation, M1–M4 and PIDA | — | `02_mayo_validation/e3_calibrated_comparators.py`, `09_factorial_and_pida/r5_mayo_image_models.py`, `e2p2_mayo_pida.py`, `f6_f7_mayo_figures.py` | Table 4, Figs. 2a, 3, 4 |
| Mask sensitivity | — | `09_factorial_and_pida/r6_mask_sensitivity.py` | Limitations, ESM |
| Relative dose 50/25/10 % | `doza_50`, `doza_25`, `doza_10` | `03_luna16_detection/generate_doses.py`, `detect.py`, `compare_conditions.py`; `04_dose_levels/run_dose_levels.py` | Table 5, Fig. 5 |
| Second realization; fixed exposure | `E1_sino_d10_s2`; `E9_sino_40mAs`, `E9_sino_20mAs` | `07_control_experiments/run_experiments.py` | Fig. 5 |
| Amplitude ±8 % | `E5_sino_d10_x092`, `E5_sino_d10_x108` | `07_control_experiments/run_e5_e2l.py` | Fig. 5 |
| Tissue matching (M1, M2) | `E2_alb_d10`, `E2_nps_d10` | `run_experiments.py` | Table 6, Fig. 6 |
| Replication of tissue matching | `E2R_alb_d10_s2`, `E2R_nps_d10_s2` | `run_experiments.py` | Table 6, Fig. 6 |
| Lung matching | `E2L_alb_d10`, `E2L_nps_d10` | `run_e5_e2l.py` | Table 6, Fig. 6 |
| Local map, one realization (M4) | `E2V_nps_d10` | `run_e2v.py` | Table 6, Fig. 6 |
| Factorial M1–M4, two realizations | `Fa_*`, `Fb_*` (`M1_alb_stat`, `M2_nps_stat`, `M3_alb_harta`, `M4_nps_harta`) | `09_factorial_and_pida/r3_factorial_luna16.py`, `r4_contrasts.py` | Table 8, Fig. 6 |
| PIDA on LUNA16 | `PIDA_global_d10`, `PIDA_plaman_d10` | `09_factorial_and_pida/e2p3_pida_luna16.py` | Table 6, Fig. 6 |
| FROC audit | — | `09_factorial_and_pida/r1_cpm_audit.py` | Table 7, Fig. 7 |
| −1024 HU floor audit | — | `r3_factorial_luna16.py --audit-plafon` | Results |
| 150 HU stratum threshold | — | `09_factorial_and_pida/r2_hu_threshold.py` | Table 9 |
| Strata and nodules | — | `05_natural_noise/`, `06_nodule_level/` (A1–A9) | Table 6, Fig. 8 |
| Patient-level bootstrap | — | `08_checks/patient_bootstrap.py`, `audit_split.py` | Results |

Each script documents in its docstring:
- its inputs and outputs;
- its run time;
- any rule fixed before running.

Long GPU runs can be started through `scripts/run_on_free_gpu.sh`. `08_checks/extract_numbers.py` collects every CPM
comparison into one table for checking against the manuscript.

## Results folder

`results/` mirrors the experiment folders, for example `results/09_factorial_and_pida/rezultate/art1/r4_contraste/`.
The figure scripts read it by default. To use your own outputs instead, set `NOISE_STUDY_RESULTS` to a folder with the
same layout.

It also contains:
- `predictions/pas4/<condition>/detectie/result_all.csv`: out-of-fold detector predictions for every condition
  above (one row per candidate: series UID, world coordinates, probability);
- `predictions/pas5/`: DICOM metadata and the measured simulated noise per scan;
- `luna16_evaluation/`: the LUNA16 annotations used by the FROC evaluation.

The following are not included:
- **Fig. 3:** it shows a Mayo CT section, so it must be regenerated from the Mayo data with `f6_f7_mayo_figures.py`.
- **Denoising conditions (`D_*`):** these belong to a separate study. Their entries were removed from
  `06_nodule_level/rezultate/a9/a9_prag_intern.json`, `08_checks/rezultate/bootstrap_pacient.json` and
  `cifre_comparatii.csv`. A few scripts (`patient_bootstrap.py`, `a9_internal_threshold.py`) still list these
  conditions and skip them when their predictions are absent.

## Names in the code

The code was written in Romanian and its comments were translated into English. The following were kept unchanged, so
that the code and the archived results stay identical to those used in the paper:
- identifiers;
- JSON keys;
- command-line flags;
- folder names.

| Romanian | English | Romanian | English |
|---|---|---|---|
| `rezultate` | results | `doza_10` | 10 % of the acquired dose |
| `pas4`, `pas9` | step 4, step 9 | `sino` | projection-domain simulator (M5) |
| `selectii` | scan selections | `alb` / `nps` | white / NPS-textured noise |
| `detectie` | detection outputs | `stat` / `harta` | global amplitude / local variance map |
| `date` | data | `plaman` / `tesut` | lung / soft tissue |
| `--doze` | dose fractions | `mediana`, `IC95` | median, 95 % CI |
| `--realizari` | realizations | `perechi` | condition pairs |
| `--folduri` | folds | `straturi` | strata |
| `--kerneluri` | DICaugment kernel folder | `castig` | gain |
| `--lista`, `--selectie` | scan list / selection file | `prag` | threshold |
| `--doar-grafice` | figures only | `*_rezumat.json` | summary file |
| `--fara-detectie` | skip the detector | `pacienti` | patients |

## Licences and data use

- **Code:** MIT (`LICENSE`).
- **DICaugment NPS kernels** in `noise_models/dicaugment_kernels/`: MIT (`LICENSE_DICaugment`).
- **Files derived from the MONAI tutorials** in `detector/code/`: Apache-2.0, as stated in their headers.
- **LUNA16 annotations and the predictions derived from LUNA16:** CC BY 4.0. Please cite the LUNA16 challenge and
  LIDC-IDRI.
- **Mayo data:** obtained from TCIA under its licence; not redistributed here.

## Citation

If you use this code, please cite it with the metadata in `CITATION.cff`, together with the article.
