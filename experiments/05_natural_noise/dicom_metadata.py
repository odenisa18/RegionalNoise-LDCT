#!/usr/bin/env python3
"""Step 5a: the REAL dose of each LUNA16 scan, from the original DICOM header (LIDC-IDRI, TCIA).

The LUNA16 .mhd files do not keep the exposure parameters. The UID of each LUNA16 scan is the LIDC-IDRI
SeriesInstanceUID, so for each scan ONE DICOM image is downloaded (middle slice, ~0.5 MB) through the public NBIA API
and mAs, tube current, time, kVp, CTDIvol, kernel, manufacturer, model and slice thickness are read. Resumable, no GPU.

  python dicom_metadata.py            -> $NOISE_STUDY_HOME/project/results/step5/metadata_dicom.json
"""
import argparse
import json
import os
import sys
import tempfile
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.join(HERE, "..", "03_luna16_detection")
sys.path.insert(0, P3)
from common import PROJECT  # noqa: E402

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
TAGS = {  # DICOM keyword -> field name
    "0008|0070": "manufacturer", "0008|1090": "model", "0018|0060": "kvp", "0018|1150": "exposure_time_ms",
    "0018|1151": "tube_current_ma", "0018|1152": "exposure_mas", "0018|9345": "ctdivol", "0018|1210": "kernel",
    "0018|0050": "slice_thickness_mm", "0018|1100": "recon_diameter_mm", "0018|0090": "data_collection_diameter_mm",
    "0018|1160": "filter_type", "0018|9311": "spiral_pitch", "0028|0030": "pixel_spacing",
}
NUMERIC = {"kvp", "exposure_time_ms", "tube_current_ma", "exposure_mas", "ctdivol", "slice_thickness_mm",
           "recon_diameter_mm", "data_collection_diameter_mm", "spiral_pitch"}


def fetch(url, tries=5, binary=False):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            return data if binary else json.loads(data)
        except Exception as e:  # noqa: BLE001
            if t == tries - 1:
                raise
            print(f"   retry ({e})", flush=True)
            time.sleep(10 * (t + 1))


def read_tags(path):
    import SimpleITK as sitk
    rd = sitk.ImageFileReader()
    rd.SetFileName(path)
    rd.LoadPrivateTagsOn()
    rd.ReadImageInformation()
    out = {}
    for k, name in TAGS.items():
        if rd.HasMetaDataKey(k):
            v = rd.GetMetaData(k).strip()
            if name in NUMERIC:
                try:
                    v = float(v.split("\\")[0])
                except ValueError:
                    v = None
            out[name] = v
    # the "Exposure" field is unreliable across manufacturers (GE in LIDC: 1031 for 160 mA x 0.478 s = 76 mAs),
    # so mAs = current x time when both exist; the raw field is kept in exposure_tag
    out["exposure_tag"] = out.pop("exposure_mas", None)
    if out.get("tube_current_ma") and out.get("exposure_time_ms"):
        out["exposure_mas"] = out["tube_current_ma"] * out["exposure_time_ms"] / 1000.0
        out["exposure_mas_source"] = "current x time"
    else:
        out["exposure_mas"] = out["exposure_tag"]
        out["exposure_mas_source"] = "Exposure field"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-list", default=os.path.join(P3, "download_list_888.json"))
    ap.add_argument("--out", default=f"{PROJECT}/results/step5/metadata_dicom.json")
    a = ap.parse_args()
    uids = [s["uid"] for s in json.load(open(a.scan_list))["scans"]]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    meta = json.load(open(a.out)) if os.path.exists(a.out) else {}
    tmp = tempfile.mkdtemp(prefix="dicom_")
    t0 = time.time()
    for i, u in enumerate(uids, 1):
        if u in meta and "error" not in meta[u]:
            continue
        try:
            sops = [d["SOPInstanceUID"] for d in fetch(f"{API}/getSOPInstanceUIDs?" + urllib.parse.urlencode(
                {"SeriesInstanceUID": u, "format": "json"}))]
            if not sops:
                raise RuntimeError("series not found in NBIA")
            sop = sorted(sops)[len(sops) // 2]
            data = fetch(f"{API}/getSingleImage?" + urllib.parse.urlencode(
                {"SeriesInstanceUID": u, "SOPInstanceUID": sop}), binary=True)
            p = os.path.join(tmp, "x.dcm")
            open(p, "wb").write(data)
            meta[u] = {**read_tags(p), "n_images": len(sops)}
            os.remove(p)
        except Exception as e:  # noqa: BLE001
            meta[u] = {"error": str(e)}
        m = meta[u]
        print(f"[{i}/{len(uids)}] {u[-12:]}: {m.get('manufacturer', '?')} | {m.get('exposure_mas')} mAs | "
              f"{m.get('kvp')} kVp | {m.get('kernel')} {('ERROR ' + m['error']) if 'error' in m else ''}", flush=True)
        if i % 20 == 0:
            json.dump(meta, open(a.out, "w"), indent=1)
    json.dump(meta, open(a.out, "w"), indent=1)
    ok = sum(1 for u in uids if u in meta and "error" not in meta[u])
    mas = sum(1 for u in uids if meta.get(u, {}).get("exposure_mas"))
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min: {ok}/{len(uids)} scans with header, {mas} with mAs -> {a.out}")
    if ok < len(uids):
        print("Some failed: run the same command again (it resumes what is missing).")


if __name__ == "__main__":
    main()
