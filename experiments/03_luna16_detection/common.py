"""Shared paths and helpers for the LUNA16 detection experiments (imported by most experiment scripts)."""
import json
import os
import zlib

HOME = os.environ.get("NOISE_STUDY_HOME", "/data/noise_study")  # data root (see README, "Data layout")
MDET = f"{HOME}/monai_det"
T = f"{MDET}/tutorials/detection"                 # MONAI detection tutorial (luna16_prepare_images.py, luna16_testing.py)
SPLIT = f"{MDET}/datasplit_v4"                     # 10-fold split: test fold k = official LUNA16 subset k
CFG = "./config/config_train_luna16_16g.json"      # configuration used to train and evaluate the detector
MODELS = f"{T}/trained_models_v4"                  # model_luna16_fold<k>.pt (frozen, read-only)
RESAMPLED_V4 = f"{MDET}/resampled"                 # resampled volumes used in the baseline evaluation
HERE = os.path.dirname(os.path.abspath(__file__))
DET_CODE = os.path.join(HERE, "..", "..", "evaluation")  # froc_luna16.py (reproduces the official LUNA16 script)
ANN = f"{HOME}/luna16_eval/evalfix/annotations"    # annotations.csv, annotations_excluded.csv

PROJECT = f"{HOME}/project"
ORIG = f"{PROJECT}/data/luna16_orig"                   # original LUNA16 CTs (.mhd + .raw)
OUT = f"{PROJECT}/results/step3"
SIM_DIR = os.path.join(HERE, "..", "..", "simulator")
CONFIG_NOISE = os.path.join(HERE, "..", "..", "configs", "simulator_mayo_calibrated.json")
THRESHOLD = 0.4263   # operating threshold of the detector (pooled over the 10 folds)


def uid_of(image):
    b = os.path.basename(image)
    for ext in (".nii.gz", ".mhd"):
        if b.endswith(ext):
            return b[: -len(ext)]
    return b


def stable(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def fold_entries(k):
    """Test entries of fold k (the 'validation' list of datasplit_v4)."""
    return json.load(open(f"{SPLIT}/dataset_fold{k}.json"))["validation"]


def cond_name(f):
    return "original" if float(f) >= 1.0 else f"dose_{int(round(float(f) * 100))}"


def load_selection(path):
    return json.load(open(path))["scans"]
