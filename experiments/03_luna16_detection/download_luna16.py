#!/usr/bin/env python3
"""Downloads the original LUNA16 CTs (.mhd + .raw) from Zenodo, only the requested scans.

From each subsetN.zip only the central directory and the scan's files are read, with HTTP Range requests; zipfile
checks CRC32 on extraction, so a file damaged in transfer raises an error. Resumable: completed scans are skipped.
Python standard library only.

  python3 download_luna16.py --scan-list selection_50.json
  python3 download_luna16.py --scan-list download_list_888.json        (all 888, ~1-2 days)
"""
import argparse
import json
import os
import sys
import time
import urllib.request
import zipfile

from common import ORIG

RECORD = {i: 3723295 for i in range(7)} | {i: 4121926 for i in (7, 8, 9)}
BLOCK = 8 * 1024 * 1024


class HttpFile:
    """Remote file for zipfile, read in large blocks (few requests)."""

    def __init__(self, url):
        self.url, self.pos, self.buf_start, self.buf = url, 0, 0, b""
        with self._get(0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, first, last, tries=6):
        for k in range(tries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}",
                                                                "User-Agent": "luna16-fetch/1.0"})
                r = urllib.request.urlopen(req, timeout=300)
                if r.status != 206:
                    raise RuntimeError("the server does not accept range requests")
                return r
            except Exception as e:  # noqa: BLE001
                if k == tries - 1:
                    raise
                wait = 30 * (k + 1)
                print(f"    retry in {wait} s ({e})", flush=True)
                time.sleep(wait)

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        end = self.pos + n
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            last = min(self.size, max(end, self.pos + BLOCK)) - 1
            with self._get(self.pos, last) as r:
                self.buf, self.buf_start = r.read(), self.pos
        data = self.buf[self.pos - self.buf_start:end - self.buf_start]
        self.pos += len(data)
        return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-list", required=True, help="selection_50.json or download_list_888.json")
    ap.add_argument("--out", default=ORIG)
    a = ap.parse_args()
    scans = json.load(open(a.scan_list))["scans"]
    os.makedirs(a.out, exist_ok=True)
    zips, t0, done_mb = {}, time.time(), 0.0
    for i, s in enumerate(scans, 1):
        uid, sub = s["uid"], int(s["fold"])
        try:
            if sub not in zips:
                zips[sub] = zipfile.ZipFile(HttpFile(f"https://zenodo.org/records/{RECORD[sub]}/files/subset{sub}.zip"))
            z = zips[sub]
            for ext in (".mhd", ".raw"):
                info = z.getinfo(f"subset{sub}/{uid}{ext}")
                dst = os.path.join(a.out, uid + ext)
                if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
                    continue
                with z.open(info) as src, open(dst + ".part", "wb") as fh:
                    while chunk := src.read(BLOCK):
                        fh.write(chunk)
                os.replace(dst + ".part", dst)
                done_mb += info.compress_size / 2 ** 20
            el = time.time() - t0
            print(f"[{i}/{len(scans)}] subset{sub} {uid[-12:]} done | {done_mb:.0f} MB downloaded, "
                  f"{done_mb / max(el, 1):.2f} MB/s", flush=True)
        except KeyboardInterrupt:
            sys.exit("stopped; run the same command again to resume")
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(scans)}] {uid}: ERROR {e} (skipped; run again later)", flush=True)
            zips.pop(sub, None)
    ok = sum(os.path.exists(os.path.join(a.out, s["uid"] + ".mhd")) and
             os.path.exists(os.path.join(a.out, s["uid"] + ".raw")) for s in scans)
    print(f"COMPLETE: {ok}/{len(scans)} scans in {a.out}")


if __name__ == "__main__":
    main()
