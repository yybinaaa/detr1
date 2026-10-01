from pathlib import Path
import subprocess, time, sys, hashlib, json

R = Path("/home/seu/Desktop/detr")
name = sys.argv[1]
if name == "dino":
    url = "https://hf-mirror.com/wdy413/DINO/resolve/1132611d793447e7768883e9403c120d29515cd5/checkpoint0011_4scale.pth"
    stem = "dino_original.pth"
    expected_hash = "0bcd6b0c33d60ed33461ce6f02ce5797a819c7c02eb7e15b76adfb6df307955a"
    expected_size = None
else:
    url = "https://api.github.com/repos/IDEA-Research/detrex-storage/releases/assets/78519769?download=1"
    stem = "dn_detrex.pth"
    expected_hash = None
    expected_size = 525074152
p = R / "weights/downloads" / (stem + ".part")
for attempt in range(12):
    cmd = [
        "curl",
        "-fL",
        "--http1.1",
        "-C",
        "-",
        "--connect-timeout",
        "15",
        "--max-time",
        "240",
        "--speed-time",
        "20",
        "--speed-limit",
        "1024",
        "-H",
        "Accept: application/octet-stream",
        url + ("&" if "?" in url else "?") + "retry=" + str(int(time.time())),
        "-o",
        str(p),
    ]
    code = subprocess.call(cmd)
    print("ATTEMPT", attempt, code, p.stat().st_size if p.exists() else 0, flush=True)
    if code == 0:
        size = p.stat().st_size
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert expected_size is None or size == expected_size, (size, expected_size)
        assert expected_hash is None or sha == expected_hash, (sha, expected_hash)
        dest = p.with_suffix("")
        p.replace(dest)
        (R / "reports" / ("download_" + name + "_verified.json")).write_text(
            json.dumps(
                {"file": str(dest), "source": url, "bytes": size, "sha256": sha, "status": "downloaded"},
                indent=2,
            )
        )
        print("COMPLETE", name, size, sha, flush=True)
        break
    time.sleep(2)
else:
    raise RuntimeError("Download attempts exhausted")
