from pathlib import Path
import subprocess, concurrent.futures, os, json, time

r = Path("/home/seu/Desktop/detr")
repos = {
    "detr": "facebookresearch/detr",
    "deformable_detr": "fundamentalvision/Deformable-DETR",
    "dab_detr": "IDEA-Research/DAB-DETR",
    "dn_detr": "IDEA-Research/DN-DETR",
    "dino": "IDEA-Research/DINO",
}


def clone(pair):
    name, repo = pair
    dest = r / "repos" / name
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if dest.exists():
        return {"name": name, "status": "already_exists"}
    try:
        p = subprocess.run(
            [
                "git",
                "-c",
                "http.version=HTTP/1.1",
                "clone",
                "--depth",
                "1",
                "https://github.com/" + repo + ".git",
                str(dest),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        result = {
            "name": name,
            "status": "success" if p.returncode == 0 else "failed",
            "log": (p.stdout + p.stderr)[-3000:],
        }
    except Exception as e:
        result = {"name": name, "status": "failed", "error": repr(e)}
    print(json.dumps(result), flush=True)
    return result


with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    results = list(pool.map(clone, repos.items()))
(r / "reports/repositories_clone.json").write_text(json.dumps(results, indent=2))
