#!/usr/bin/env python3
"""Download the Mayo LDCT-and-Projection-Data CHEST image series (Siemens: full dose + low dose images).

Source: TCIA NBIA public REST API (collection licence for chest: CC BY 4.0, no login needed).
Only reconstructed IMAGE series are downloaded (~18 GB); the raw projection series (~230 GB) are skipped.

Layout produced:
    <out>/<PatientID>/full_dose/*.dcm
    <out>/<PatientID>/low_dose/*.dcm
    <out>/series_mayo_chest.json      (metadata of the selected series)
    <out>/manifest_mayo_chest.csv     (what was downloaded, file counts)

Resumable: a series with a ".done" marker is skipped. Uses only the Python standard library.

Usage:
    python3 download_mayo.py --out $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest --dry-run
    python3 download_mayo.py --out $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest --limit 2
    python3 download_mayo.py --out $NOISE_STUDY_HOME/articol_zgomot/date/mayo_chest
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "LDCT-and-Projection-Data"
WANTED = {"full dose images": "full_dose", "low dose images": "low_dose"}
UA = "articol-zgomot-ct-downloader/1.0"


def get_json(url, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}: {e}", flush=True)
            time.sleep(5 * (k + 1))


def select_series(include_ge=False):
    url = f"{API}/getSeries?" + urllib.parse.urlencode({"Collection": COLLECTION, "format": "json"})
    allser = get_json(url)
    sel = []
    for s in allser:
        desc = (s.get("SeriesDescription") or "").strip().lower()
        if desc not in WANTED:
            continue
        if (s.get("BodyPartExamined") or "").upper() != "CHEST" and not str(s.get("PatientID", "")).startswith("C"):
            continue
        manu = (s.get("Manufacturer") or "").lower()
        if "siemens" not in manu and not include_ge:
            continue  # low-dose reconstructed images exist only for Siemens; GE full-dose alone is not paired
        s["_kind"] = WANTED[desc]
        sel.append(s)
    sel.sort(key=lambda s: (s["PatientID"], s["_kind"]))
    return allser, sel


def download_series(s, out, tries=4):
    dest = os.path.join(out, s["PatientID"], s["_kind"])
    done = os.path.join(dest, ".done")
    if os.path.exists(done):
        return s, "skip", len([f for f in os.listdir(dest) if f.endswith(".dcm")])
    os.makedirs(dest, exist_ok=True)
    tmp = os.path.join(out, "_tmp", s["SeriesInstanceUID"] + ".zip.part")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    url = f"{API}/getImage?" + urllib.parse.urlencode({"SeriesInstanceUID": s["SeriesInstanceUID"]})
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=4 << 20)
            with zipfile.ZipFile(tmp) as z:
                bad = z.testzip()
                if bad:
                    raise IOError(f"corrupt member {bad}")
                n = 0
                for m in z.infolist():
                    if m.filename.lower().endswith(".dcm"):
                        z.extract(m, dest)
                        n += 1
            # flatten any sub-folders created by the zip
            for root, _, files in os.walk(dest):
                if root == dest:
                    continue
                for fn in files:
                    shutil.move(os.path.join(root, fn), os.path.join(dest, fn))
            for root, dirs, _ in os.walk(dest, topdown=False):
                for d in dirs:
                    try:
                        os.rmdir(os.path.join(root, d))
                    except OSError:
                        pass
            os.remove(tmp)
            expected = int(s.get("ImageCount") or 0)
            if expected and n != expected:
                raise IOError(f"got {n} dcm files, expected {expected}")
            with open(done, "w") as f:
                f.write(f"{s['SeriesInstanceUID']}\t{n}\n")
            return s, "ok", n
        except Exception as e:  # noqa: BLE001
            print(f"  {s['PatientID']}/{s['_kind']} attempt {k + 1} failed: {e}", flush=True)
            time.sleep(10 * (k + 1))
    return s, "FAILED", 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="destination folder")
    ap.add_argument("--limit", type=int, default=0, help="only the first N patients (for a quick test)")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
    ap.add_argument("--include-ge", action="store_true", help="also GE full-dose images (no paired low dose)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    allser, sel = select_series(a.include_ge)
    if a.limit:
        keep = sorted({s["PatientID"] for s in sel})[: a.limit]
        sel = [s for s in sel if s["PatientID"] in keep]
    pats = sorted({s["PatientID"] for s in sel})
    gb = sum(int(s.get("FileSize") or 0) for s in sel) / 1e9
    print(f"Collection series: {len(allser)} | selected: {len(sel)} series, {len(pats)} patients, {gb:.1f} GB")
    for kind in WANTED.values():
        print(f"  {kind}: {sum(1 for s in sel if s['_kind'] == kind)} series")
    unpaired = [p for p in pats if {s['_kind'] for s in sel if s['PatientID'] == p} != set(WANTED.values())]
    if unpaired:
        print(f"  WARNING: patients without both doses: {unpaired}")
    with open(os.path.join(a.out, "series_mayo_chest.json"), "w") as f:
        json.dump(sel, f, indent=1)
    free = shutil.disk_usage(a.out).free / 1e9
    print(f"Free space at destination: {free:.0f} GB")
    if a.dry_run:
        return 0
    if free < gb * 1.3:
        print("Not enough free space (need ~1.3x the download size).")
        return 1

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(download_series, s, a.out) for s in sel]
        for i, fu in enumerate(as_completed(futs), 1):
            s, status, n = fu.result()
            rows.append([s["PatientID"], s["_kind"], s["Manufacturer"], s["SeriesInstanceUID"], n, status])
            el = (time.time() - t0) / 60
            print(f"[{i}/{len(sel)}] {s['PatientID']} {s['_kind']}: {status} ({n} files) | {el:.1f} min", flush=True)
    rows.sort()
    with open(os.path.join(a.out, "manifest_mayo_chest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "kind", "manufacturer", "series_uid", "n_files", "status"])
        w.writerows(rows)
    shutil.rmtree(os.path.join(a.out, "_tmp"), ignore_errors=True)
    failed = [r for r in rows if r[-1] == "FAILED"]
    print(f"Done in {(time.time() - t0) / 60:.1f} min. ok/skip: {len(rows) - len(failed)}, failed: {len(failed)}")
    if failed:
        print("Re-run the same command to retry the failed series.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
