#!/usr/bin/env python3
"""V1: is the internal validation of the detector separate from training and test, in every fold?

Reads the saved v4 splits (detector/datasplit_v4/dataset_fold*.json) and the training/testing code, and checks:
  1. "training", "val_internal" (epoch selection) and "validation" (= the fold's TEST subset) share no scan;
  2. each LUNA16 scan is in a test set exactly once (888 in total) -> out-of-fold predictions;
  3. the internal validation has 27 scans with nodules and 13 without, in every fold;
  4. patient LIDC-IDRI-0332 (two scans) is never on both sides of a split;
  5. the training code reads "training" for training and "val_internal" for epoch selection; the testing code reads
     "validation".
CPU only:  python audit_split.py   -> results/audit_split_detector.json; exit code 1 if any check fails.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.normpath(os.path.join(HERE, "..", "..", "detector"))
P0332 = {"1.3.6.1.4.1.14519.5.2.1.6279.6001.316900421002460665752357657094",
         "1.3.6.1.4.1.14519.5.2.1.6279.6001.159996104466052855396410079250"}


def uid(e):
    return e["image"].split("/")[0]


def main():
    folds, checks, test_all = [], {}, []
    for k in range(10):
        d = json.load(open(os.path.join(V4, "datasplit_v4", f"dataset_fold{k}.json")))
        tr, vi, te = (set(map(uid, d[key])) for key in ("training", "val_internal", "validation"))
        test_all += list(te)
        sides = [name for name, s in (("training", tr), ("val_internal", vi), ("test", te)) if s & P0332]
        # correct if the scans of patient 0332 present in the fold are all on the same side
        p0332_ok = len(sides) <= 1
        folds.append({"fold": k, "training": len(tr), "val_internal": len(vi), "test": len(te),
                      "val_internal_with_nodules": sum(1 for e in d["val_internal"] if e["box"]),
                      "tr&val": len(tr & vi), "tr&test": len(tr & te), "val&test": len(vi & te),
                      "0332_parts": sides, "0332_ok": p0332_ok})
    checks["without_overlaps"] = all(f["tr&val"] == f["tr&test"] == f["val&test"] == 0 for f in folds)
    checks["test_888_unique"] = len(test_all) == 888 and len(set(test_all)) == 888
    checks["val_internal_27_13"] = all(f["val_internal"] == 40 and f["val_internal_with_nodules"] == 27 for f in folds)
    checks["patient_0332"] = all(f["0332_ok"] for f in folds)
    train_src = open(os.path.join(V4, "code", "luna16_training_v4.py"), encoding="utf-8").read()
    test_src = open(os.path.join(V4, "code", "luna16_testing.py"), encoding="utf-8").read()
    keys_train = re.findall(r'data_list_key="(\w+)"', train_src)
    keys_test = re.findall(r'data_list_key="(\w+)"', test_src)
    checks["code_keys_correct"] = keys_train == ["training", "val_internal"] and keys_test == ["validation"]
    out = {"checks": checks, "keys_code_training": keys_train, "keys_code_testing": keys_test, "folds": folds}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "audit_split_detector.json"), "w"), indent=1)
    for f in folds:
        print(f"fold {f['fold']}: training {f['training']}, internal val. {f['val_internal']} "
              f"({f['val_internal_with_nodules']} with nodules), test {f['test']} | overlaps "
              f"{f['tr&val']}/{f['tr&test']}/{f['val&test']} | 0332: {','.join(f['0332_parts']) or '-'}")
    for k, v in checks.items():
        print(f"{'OK  ' if v else 'FAIL'} {k}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
