#!/usr/bin/env python
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request, json, os, time, hashlib

R = Path(__file__).resolve().parents[1]
url = json.loads((R / "weights/download_parts/source_url.json").read_text())
total = 172373587
original_chunk = 4 * 1024 * 1024
target = R / "weights/rtdetr_r50vd_coco.pth.assembling"
fd = os.open(target, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
os.ftruncate(fd, total)
ranges = []
reused = 0
for start in range(0, total, original_chunk):
    end = min(total, start + original_chunk)
    part = R / "weights/download_parts" / f"{start:012d}.part"
    size = part.stat().st_size if part.exists() else 0
    assert 0 <= size <= end - start
    if size:
        buf = part.read_bytes()
        os.pwrite(fd, buf, start)
        reused += len(buf)
    for begin in range(start + size, end, 512 * 1024):
        ranges.append((begin, min(end, begin + 512 * 1024) - 1))
print("REUSED_MB", reused / 1e6, "remaining_ranges", len(ranges), flush=True)


def fetch(bounds):
    begin, end = bounds
    pos = begin
    for attempt in range(8):
        try:
            request = urllib.request.Request(
                url, headers={"Range": f"bytes={pos}-{end}", "User-Agent": "curl/8.0"}
            )
            started = time.monotonic()
            with urllib.request.urlopen(request, timeout=20) as r:
                if r.headers.get("Content-Range") != f"bytes {pos}-{end}/{total}":
                    raise RuntimeError("Range mismatch")
                while pos <= end:
                    block = r.read(min(64 * 1024, end - pos + 1))
                    if not block:
                        raise RuntimeError("Short range")
                    written = os.pwrite(fd, block, pos)
                    if written != len(block):
                        raise RuntimeError("Short write")
                    pos += len(block)
                    if time.monotonic() - started > 35 and pos <= end:
                        raise TimeoutError("Restart slow connection")
            assert pos == end + 1
            return
        except Exception as e:
            if pos == end + 1:
                return
            if attempt == 7:
                raise
            time.sleep(0.5)


with ThreadPoolExecutor(max_workers=32) as pool:
    for i, f in enumerate(as_completed([pool.submit(fetch, b) for b in ranges]), 1):
        f.result()
        print("range_done", i, "/", len(ranges), flush=True)
os.fsync(fd)
os.close(fd)
h = hashlib.sha256()
with target.open("rb") as f:
    while data := f.read(1024 * 1024):
        h.update(data)
final = R / "weights/rtdetr_r50vd_coco.pth"
target.replace(final)
(R / "weights/SHA256SUMS").write_text(h.hexdigest() + "  " + final.name + "\n")
print("WEIGHTS_SUCCESS", h.hexdigest(), flush=True)
