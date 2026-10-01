from pathlib import Path
import requests, concurrent.futures, hashlib, json, time

r = Path("/home/seu/Desktop/detr")
d = r / "weights/downloads"
items = [
    (
        "dino_original.pth",
        "https://hf-mirror.com/wdy413/DINO/resolve/1132611d793447e7768883e9403c120d29515cd5/checkpoint0011_4scale.pth",
    ),
    (
        "dab_hf.safetensors",
        "https://hf-mirror.com/IDEA-Research/dab-detr-resnet-50/resolve/d8e2856ee1f7a28088f0b8069ceebf2a44cb5042/model.safetensors",
    ),
    (
        "deform_hf.safetensors",
        "https://hf-mirror.com/SenseTime/deformable-detr/resolve/83ecd26945199939cb82806f988ddebdb71e6f43e/model.safetensors",
    ),
    (
        "dn_detrex.pth",
        "https://github.com/IDEA-Research/detrex-storage/releases/download/v0.1.0/dn_detr_r50_50ep.pth",
    ),
]


def f(item):
    name, url = item
    p = d / name
    try:
        response = requests.get(url, stream=True, timeout=(15, 60))
        response.raise_for_status()
        h = hashlib.sha256()
        size = 0
        with p.with_suffix(p.suffix + ".part").open("wb") as out:
            for chunk in response.iter_content(2**20):
                out.write(chunk)
                h.update(chunk)
                size += len(chunk)
        p.with_suffix(p.suffix + ".part").replace(p)
        row = {"file": name, "url": url, "bytes": size, "sha256": h.hexdigest(), "status": "success"}
    except Exception as e:
        row = {"file": name, "url": url, "status": "failed", "error": str(e)}
    print(json.dumps(row), flush=True)
    return row


with concurrent.futures.ThreadPoolExecutor(4) as ex:
    result = list(ex.map(f, items))
(r / "reports/coco_downloads_v2.json").write_text(json.dumps(result, indent=2))
