"""Prepares RetinaNet "v4" training: 10 folds over the 888 LUNA16 scans (601 with nodules + 287 without).

Run once on the training machine (seconds), inside the MONAI tutorials folder (see detector/README section in the
main README). Outputs:
  monai_det/datasplit_v4/dataset_fold<k>.json   keys: training / val_internal / validation (= official subset k)
  monai_det/datasplit_v4/mhd_negatives.json     the 287 scans without nodules, for resampling
  monai_det/datasplit_v4/summary.csv            scans with/without nodules per part and fold
  config/environment_luna16_v4_*.json           separate paths: trained_models_v4/, result_v4/, tfevent_train_v4/
  luna16_training_v4.py, generate_transforms_v4.py   patched copies of the tutorial scripts

Split rules:
  - test of fold k = all scans of official subset k (with and without nodules);
  - internal validation = 5% of the scans with nodules + 5% of those without, from the other 9 subsets (stratified);
  - patient LIDC-IDRI-0332 has one scan in subset 2 and one in subset 6: when one is in the test set, the other is
    removed from training; in the other folds both stay in training (never in internal validation).
"""
import csv
import glob
import json
import os
import random
import re

ROOT = os.environ.get("NOISE_STUDY_HOME", "/data/noise_study") + "/monai_det"
T = f"{ROOT}/tutorials/detection"
SPLIT = f"{ROOT}/datasplit/LUNA16_datasplit"
OUT = f"{ROOT}/datasplit_v4"
IMG = "/dev/shm/luna16/images"
RAW_FLAT = f"{ROOT}/raw_flat/"
RESAMPLED = f"{ROOT}/resampled/"
PATIENT_0332 = {
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.159996104466052855396410079250": 2,
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.316900421002460665752357657094": 6,
}
VAL_FRACTION = 0.05


def uid_of(image):
    b = os.path.basename(image)
    for ext in (".nii.gz", ".mhd"):
        if b.endswith(ext):
            return b[: -len(ext)]
    raise ValueError(f"unknown extension: {image}")


def patch(src, dst, replacements):
    s = open(src).read()
    for pattern, new in replacements:
        s, n = re.subn(pattern, lambda m, new=new: new, s)
        if n != 1:
            raise SystemExit(f"ERROR: in {src} the pattern {pattern!r} occurs {n} times (expected 1). Nothing written.")
    open(dst, "w").write(s)
    print("written:", dst)


def main():
    os.chdir(T)

    # 1) scan -> official subset
    subset = {}
    for k in range(10):
        for f in glob.glob(f"{IMG}/subset{k}/*.mhd"):
            subset[os.path.basename(f)[:-4]] = k
    assert len(subset) == 888, f"expected 888 scans in {IMG}, found {len(subset)}"
    for u, k in PATIENT_0332.items():
        assert subset[u] == k, f"scan {u} of patient 0332 is not in subset {k}"

    # 2) scans with nodules, from the original MONAI splits
    orig = {k: json.load(open(f"{SPLIT}/dataset_fold{k}.json")) for k in range(10)}
    pos = {uid_of(e["image"]): e for e in orig[0]["training"] + orig[0]["validation"]}
    assert len(pos) == 601, f"expected 601 scans with nodules, found {len(pos)}"
    for k in range(10):
        wrong = [uid_of(e["image"]) for e in orig[k]["validation"] if subset[uid_of(e["image"])] != k]
        assert not wrong, f"MONAI fold {k} does not match official subset {k}: {wrong[:3]}"
    neg = sorted(set(subset) - set(pos))
    assert len(neg) == 287, f"expected 287 scans without nodules, found {len(neg)}"

    some_uid, some_entry = next(iter(pos.items()))
    nii_template = some_entry["image"].replace(some_uid, "{uid}")
    mhd_entry = json.load(open(f"{SPLIT}/mhd_original/dataset_fold0.json"))["training"][0]
    mhd_template = mhd_entry["image"].replace(uid_of(mhd_entry["image"]), "{uid}")
    print("resampled image pattern:", nii_template, "| original:", mhd_template)

    def entry(u):
        return pos[u] if u in pos else {"box": [], "image": nii_template.format(uid=u), "label": []}

    # 3) split files
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for k in range(10):
        test = sorted(u for u in subset if subset[u] == k)
        removed = [u for u in PATIENT_0332 if k in PATIENT_0332.values() and PATIENT_0332[u] != k]
        pool = sorted(u for u in subset if subset[u] != k and u not in removed)
        rng = random.Random(k)
        val = []
        for group in ([u for u in pool if u not in pos], [u for u in pool if u in pos]):  # negatives first
            candidates = [u for u in group if u not in PATIENT_0332]
            val += sorted(rng.sample(candidates, round(VAL_FRACTION * len(group))))
        train = [u for u in pool if u not in set(val)]
        assert not (set(train) & set(test)) and not (set(val) & set(test)) and not (set(train) & set(val))
        assert len(train) + len(val) + len(test) + len(removed) == 888
        assert val[-1] in pos  # the last validation scan must have nodules (tensorboard drawing)
        json.dump(
            {"training": [entry(u) for u in train], "val_internal": [entry(u) for u in val],
             "validation": [entry(u) for u in test]},
            open(f"{OUT}/dataset_fold{k}.json", "w"), indent=1,
        )
        count = lambda us: (sum(u in pos for u in us), sum(u not in pos for u in us))
        rows.append([k, *count(train), *count(val), *count(test), len(removed)])

    header = ["fold", "train_with", "train_without", "val_with", "val_without", "test_with", "test_without", "removed_0332"]
    with open(f"{OUT}/summary.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([header] + rows)
    print("\n" + "  ".join(f"{h:>11}" for h in header))
    for r in rows:
        print("  ".join(f"{v:>11}" for v in r))
    print(f"test total: {sum(r[5] for r in rows)} with nodules + {sum(r[6] for r in rows)} without = "
          f"{sum(r[5] + r[6] for r in rows)} (expected 601 + 287 = 888)\n")

    # 4) list for resampling the negatives + smoke-test files
    json.dump({"training": [{"box": [], "image": mhd_template.format(uid=u), "label": []} for u in neg],
               "validation": []}, open(f"{OUT}/mhd_negatives.json", "w"), indent=1)
    f0 = json.load(open(f"{OUT}/dataset_fold0.json"))
    is_neg = lambda e: len(e["box"]) == 0
    tr_neg, tr_pos = [e for e in f0["training"] if is_neg(e)][:4], [e for e in f0["training"] if not is_neg(e)][:4]
    two = [[e for e in f0["val_internal"] if is_neg(e)][0], [e for e in f0["val_internal"] if not is_neg(e)][0]]
    json.dump({"training": tr_neg + tr_pos, "val_internal": two, "validation": two},
              open(f"{OUT}/dataset_smoke.json", "w"), indent=1)

    # 5) environment files, with paths separate from v3
    for d in ("trained_models_v4", "result_v4", "tfevent_train_v4"):
        os.makedirs(d, exist_ok=True)

    def env(name, model, datalist, result):
        json.dump({"model_path": f"trained_models_v4/{model}.pt", "data_base_dir": RESAMPLED,
                   "data_list_file_path": datalist, "tfevent_path": f"tfevent_train_v4/{name}",
                   "result_list_file_path": f"result_v4/{result}.json"},
                  open(f"config/environment_luna16_v4_{name}.json", "w"), indent=4)

    for k in range(10):
        env(f"fold{k}", f"model_luna16_fold{k}", f"{OUT}/dataset_fold{k}.json", f"result_luna16_fold{k}")
    env("smoke", "smoke", f"{OUT}/dataset_smoke.json", "result_smoke")
    env("smoke_test", "smoke_last", f"{OUT}/dataset_smoke.json", "result_smoke")
    json.dump({"orig_data_base_dir": RAW_FLAT, "data_base_dir": RESAMPLED,
               "data_list_file_path": f"{OUT}/mhd_negatives.json"},
              open("config/environment_luna16_v4_prepare.json", "w"), indent=4)

    # 6) patched copies of the scripts
    # MONAI box <-> point conversions fail on an empty box list, so they are skipped for scans without nodules
    safe = ("class EmptyBoxSafe:\n"
            "    \"\"\"Applies `transform` only if the scan has boxes; otherwise puts the empty values from `fill` in the dict.\"\"\"\n\n"
            "    def __init__(self, transform, check_key, fill):\n"
            "        self.transform, self.check_key, self.fill = transform, check_key, fill\n\n"
            "    def __call__(self, data):\n"
            "        if len(data[self.check_key]) == 0:\n"
            "            d = dict(data)\n"
            "            d.update({k: v.clone() for k, v in self.fill.items()})\n"
            "            return d\n"
            "        return self.transform(data)\n\n\n")
    patch("generate_transforms.py", "generate_transforms_v4.py", [
        (r"class GenerateExtendedBoxMask\(MapTransform\):\n", safe + "class GenerateExtendedBoxMask(MapTransform):\n"),
        (r"            ConvertBoxToPointsd\(keys=\[box_key\]\),\n",
         "            EmptyBoxSafe(ConvertBoxToPointsd(keys=[box_key]), box_key, {point_key: torch.zeros((0, 8, 3))}),\n"),
        (r"            ApplyTransformToPointsd\(keys=\[point_key\], refer_keys=image_key, affine_lps_to_ras=affine_lps_to_ras\),\n",
         "            EmptyBoxSafe(\n                ApplyTransformToPointsd(keys=[point_key], refer_keys=image_key, "
         "affine_lps_to_ras=affine_lps_to_ras),\n                point_key,\n                {},\n            ),\n"),
        (r"            ConvertPointsToBoxesd\(keys=\[point_key\]\),\n",
         "            EmptyBoxSafe(ConvertPointsToBoxesd(keys=[point_key]), point_key, {box_key: torch.zeros((0, 6))}),\n"),
        (r"        extended_boxes_np = self\.generate_fg_center_boxes_np\(boxes, image_size, whole_box\)\n",
         "        if len(boxes) == 0:  # scan without nodules: no foreground region\n"
         "            return np.zeros((1,) + tuple(image_size), dtype=np.int16)\n"
         "        extended_boxes_np = self.generate_fg_center_boxes_np(boxes, image_size, whole_box)\n"),
    ])
    patch("luna16_training.py", "luna16_training_v4.py", [
        (r"import argparse\n", "import argparse\nimport os\nimport warnings\n"),
        (r"from generate_transforms import \(", "from generate_transforms_v4 import ("),
        (r"    set_determinism\(seed=0\)\n",
         "    set_determinism(seed=0)\n    warnings.filterwarnings(\"ignore\", message=\"Num foregrounds\")\n"),
        (r"data=train_data\[: int\(0\.95 \* len\(train_data\)\)\],", "data=train_data,"),
        (r"shuffle=True,\n(\s+)num_workers=\d+,",
         "shuffle=True,\n        num_workers=int(os.environ.get(\"MDET_WORKERS\", \"18\")),"),
        (r"data=train_data\[int\(0\.95 \* len\(train_data\)\) :\],",
         "data=load_decathlon_datalist(\n            args.data_list_file_path,\n            is_segmentation=True,\n"
         "            data_list_key=\"val_internal\",\n            base_dir=args.data_base_dir,\n        ),"),
        (r"val_interval = 5  # do validation every val_interval epochs",
         "val_interval = int(os.environ.get(\"MDET_VAL_INTERVAL\", \"5\"))"),
        (r"max_epochs = 300\n", "max_epochs = int(os.environ.get(\"MDET_EPOCHS\", \"300\"))\n"),
    ])
    print("\nDONE. Next: resample the 287 scans without nodules (luna16_prepare_images.py with environment_luna16_v4_prepare.json)")


if __name__ == "__main__":
    main()
