#!/usr/bin/env python3
"""Selects, once and reproducibly, the scans of the small test: from each subset (= test set of one fold),
4 scans with nodules + 1 without -> 50 scans, each evaluated by the model that did NOT see it in training.
The order within a subset is set by a hash of the UID, so the choice cannot be tuned.
Writes selectie_50.json and, with --toate, lista_descarcare_888.json (the 50 first, then the other 838).

  python select_scans.py [--toate]
"""
import argparse
import json
import os

from common import HERE, fold_entries, stable, uid_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pozitive", type=int, default=4, help="scans with nodules per subset")
    ap.add_argument("--negative", type=int, default=1, help="scans without nodules per subset")
    ap.add_argument("--toate", action="store_true", help="also write the download list of all 888")
    a = ap.parse_args()
    scans, rest = [], []
    for k in range(10):
        ent = sorted(fold_entries(k), key=lambda e: stable("selectie-pas3", uid_of(e["image"])))
        pos = [e for e in ent if len(e["box"]) > 0]
        neg = [e for e in ent if len(e["box"]) == 0]
        pick = pos[: a.pozitive] + neg[: a.negative]
        for e in pick:
            scans.append({"uid": uid_of(e["image"]), "fold": k, "n_nodules": len(e["box"]), "entry": e})
        rest += [{"uid": uid_of(e["image"]), "fold": k, "n_nodules": len(e["box"]), "entry": e}
                 for e in ent if e not in pick]
    out = os.path.join(HERE, "selectie_50.json")
    json.dump({"rule": f"per subset: first {a.pozitive} scans with nodules + {a.negative} without, ordered by "
                       f"crc32('selectie-pas3|uid')", "scans": scans}, open(out, "w"), indent=1)
    print(f"{len(scans)} scans ({sum(s['n_nodules'] > 0 for s in scans)} with nodules, "
          f"{sum(s['n_nodules'] for s in scans)} annotated nodules) -> {out}")
    if a.toate:
        out2 = os.path.join(HERE, "lista_descarcare_888.json")
        json.dump({"rule": "selectie_50 first, then the remaining scans", "scans": scans + rest}, open(out2, "w"))
        print(f"{len(scans) + len(rest)} scans in download order -> {out2}")


if __name__ == "__main__":
    main()
