"""Single source of truth for every path the training code uses.

Two roots are involved:

* ``REPO_ROOT``   - this Git repository (code, configs, collected logs/results).
* ``SERVER_ROOT`` - the original project directory on the SEU training server.
  Data, pretrained weights, virtual environments, compiled CUDA operators and
  raw training outputs stay there, exactly where they were before the code was
  reorganised.  Override with the ``DETR_SERVER_ROOT`` environment variable
  only if the whole server directory is moved.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = REPO_ROOT / "common"
MODELS_DIR = REPO_ROOT / "models"

SERVER_ROOT = Path(os.environ.get("DETR_SERVER_ROOT", "/home/seu/Desktop/detr"))
DATA_ROOT = SERVER_ROOT / "data/weld_only"
WEIGHTS_ROOT = SERVER_ROOT / "weights"
OPS_ROOT = SERVER_ROOT / "benchmarks/ops"
OUTPUTS_ROOT = SERVER_ROOT / "outputs/weld_only"
LOGS_ROOT = SERVER_ROOT / "logs"
REPORTS_ROOT = SERVER_ROOT / "reports/weld_only"
DETR_PYTHON = SERVER_ROOT / "benchmarks/.venv/bin/python"

DETR_MODELS = ["rtdetr", "detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]
BASE_VERSION = "v1_base"

# Model key used on the command line -> folder name under models/.
MODEL_FOLDERS = {name: name for name in DETR_MODELS}
MODEL_FOLDERS["yolo"] = "yolo26n"


def version_dir(model: str, version: str = BASE_VERSION) -> Path:
    """Folder of one model version, e.g. ``models/detr/v1_base``."""
    path = MODELS_DIR / MODEL_FOLDERS[model] / version
    if not path.is_dir():
        raise FileNotFoundError(f"Model version folder does not exist: {path}")
    return path


def code_dir(model: str, version: str = BASE_VERSION) -> Path:
    """Model source code of one version (upstream repository snapshot)."""
    return version_dir(model, version) / "code"


def default_output(model: str, version: str = BASE_VERSION) -> Path:
    """Raw training output on the server.

    ``v1_base`` keeps the original directory names so existing checkpoints can
    still be resumed; other versions get the version name in the folder.
    """
    if model == "yolo":
        name = "yolo26n_1280_120ep" if version == BASE_VERSION else f"yolo26n_{version}_1280_120ep"
    elif version == BASE_VERSION:
        name = f"{model}_r50_1280_120ep"
    else:
        name = f"{model}_{version}_r50_1280_120ep"
    return OUTPUTS_ROOT / name


def rtdetr_stable_coco_eval() -> Path:
    """COCO evaluator shared by every model (taken from the RT-DETR base code)."""
    return code_dir("rtdetr") / "src/data/coco/stable_coco_eval.py"
