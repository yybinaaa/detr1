from pathlib import Path
import concurrent.futures, json, gdown, requests

r = Path("/home/seu/Desktop/detr")
items = {
    "dab_detr": "1pae4Yxi0H9OOFdXZg3zXuKK9yOznhTNU",
    "dn_detr": "1kuwScU8PhN61qQOl5bbiPhKAYbzDHsWs",
    "dino": "1qD5m1NmK0kjE5hh-G17XUX751WsEG-h_",
}


def scan(pair):
    name, ident = pair
    try:
        files = gdown.download_folder(
            id=ident, output=str(r / "weights" / name), quiet=True, skip_download=True, remaining_ok=True
        )
        result = {
            "model": name,
            "files": (
                [{"id": f.id, "path": f.path, "local_path": f.local_path} for f in files] if files else []
            ),
        }
    except Exception as e:
        result = {"model": name, "error": repr(e)}
    print(json.dumps(result), flush=True)
    return result


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    results = list(pool.map(scan, items.items()))
(r / "reports/official_weights_discovery.json").write_text(json.dumps(results, indent=2))
