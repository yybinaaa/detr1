#!/usr/bin/env python
"""Download the upstream checkpoint using validated HTTP ranges."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request, time, re, hashlib

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth"
DEST = ROOT / "weights/rtdetr_r50vd_coco.pth"
CHUNKS = ROOT / "weights/download_parts"
CHUNKS.mkdir(exist_ok=True)
for attempt in range(5):
    try:
        req = urllib.request.Request(URL, headers={"Range": "bytes=0-0", "User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            direct = r.geturl()
            match = re.fullmatch(r"bytes 0-0/(\d+)", r.headers.get("Content-Range", ""))
            if not match:
                raise RuntimeError("Server did not confirm range size")
            total = int(match.group(1))
            r.read(1)
        break
    except Exception as e:
        print("Initial request retry", attempt + 1, type(e).__name__, flush=True)
        if attempt == 4:
            raise
        time.sleep(2)
chunk = 4 * 1024 * 1024


def fetch(start):
    end = min(total - 1, start + chunk - 1)
    path = CHUNKS / f"{start:012d}.part"
    if path.exists() and path.stat().st_size == end - start + 1:
        return path
    for attempt in range(4):
        try:
            offset = path.stat().st_size if path.exists() else 0
            begin = start + offset
            request = urllib.request.Request(
                direct, headers={"Range": f"bytes={begin}-{end}", "User-Agent": "RT-DETR-setup"}
            )
            with urllib.request.urlopen(request, timeout=60) as r:
                if r.headers.get("Content-Range") != f"bytes {begin}-{end}/{total}":
                    raise RuntimeError("Range mismatch")
                with path.open("ab") as f:
                    while True:
                        data = r.read(256 * 1024)
                        if not data:
                            break
                        f.write(data)
            if path.stat().st_size != end - start + 1:
                raise RuntimeError("Incomplete range")
            return path
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)


starts = list(range(0, total, chunk))
print("DOWNLOAD_START", total, "bytes", len(starts), "parts", flush=True)
with ThreadPoolExecutor(max_workers=32) as pool:
    for done, future in enumerate(as_completed([pool.submit(fetch, s) for s in starts]), 1):
        future.result()
        print("completed", done, "/", len(starts), flush=True)
temporary = DEST.with_suffix(".pth.assembling")
h = hashlib.sha256()
with temporary.open("wb") as out:
    for start in starts:
        with (CHUNKS / f"{start:012d}.part").open("rb") as part:
            while True:
                buf = part.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
                h.update(buf)
assert temporary.stat().st_size == total
temporary.replace(DEST)
(ROOT / "weights/SHA256SUMS").write_text(h.hexdigest() + "  " + DEST.name + "\n")
print("WEIGHTS_SUCCESS", h.hexdigest(), flush=True)
