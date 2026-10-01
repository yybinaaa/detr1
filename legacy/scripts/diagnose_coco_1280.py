from pathlib import Path
import sys, pickle, traceback, json, runpy

ROOT = Path("/home/seu/Desktop/detr")
from pycocotools.cocoeval import COCOeval

original = COCOeval.accumulate


def capture(self, *args, **kwargs):
    path = ROOT / "reports/coco_1280_diagnostic.pkl"
    with path.open("wb") as f:
        pickle.dump(self, f)
    try:
        return original(self, *args, **kwargs)
    except Exception:
        records = []
        tb = sys.exc_info()[2]
        while tb:
            fr = tb.tb_frame
            loc = fr.f_locals
            if fr.f_code.co_name == "accumulate":
                records.append(
                    {
                        "line": tb.tb_lineno,
                        "variables": {
                            k: {
                                "type": str(type(loc.get(k))),
                                "shape": str(getattr(loc.get(k), "shape", None)),
                                "sample": repr(loc.get(k))[:500],
                            }
                            for k in ["pr", "tp", "fp", "nd", "i", "rc", "q", "t", "k", "a", "m"]
                        },
                    }
                )
            tb = tb.tb_next
        (ROOT / "reports/coco_1280_error.json").write_text(json.dumps(records, indent=2))
        raise


COCOeval.accumulate = capture
sys.argv = [
    str(ROOT / "scripts/run_training.py"),
    "--config",
    str(ROOT / "rtdetr_pytorch/configs/weld/smoke_r50_weld_1280_b6_v4.yml"),
    "--eval-only",
    "--resume",
    "outputs/smoke_r50_weld_1280_b6/checkpoint.pth",
    "--output",
    "outputs/eval_1280_diagnostic",
]
runpy.run_path(sys.argv[0], run_name="__main__")
