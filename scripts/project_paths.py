from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "dataset" / "data.yaml"
BASE_MODEL = ROOT / "yolov8n.pt"
YOLO_RUNS_DIR = ROOT / "runs" / "detect" / "runs"
SAFETY_TRAIN_RUN_NAME = "smart_campus_safety_train"
SAFETY_EVAL_RUN_NAME = "smart_campus_safety_eval"
DEFAULT_TRAINED_MODEL = (
    YOLO_RUNS_DIR / SAFETY_TRAIN_RUN_NAME / "weights" / "best.pt"
)
MANUAL_PREDICT_DIR = ROOT / "runs" / "predict_manual"
