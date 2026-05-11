from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "dataset" / "data.yaml"
IMPROVED_DATA_YAML = ROOT / "dataset_improved" / "data.yaml"
BASE_MODEL = ROOT / "yolov8n.pt"
YOLO_RUNS_DIR = ROOT / "runs" / "detect" / "runs"
SAFETY_TRAIN_RUN_NAME = "smart_campus_safety_train"
SAFETY_EVAL_RUN_NAME = "smart_campus_safety_eval"
DEFAULT_TRAINED_MODEL = (
    YOLO_RUNS_DIR / SAFETY_TRAIN_RUN_NAME / "weights" / "best.pt"
)
FINAL_TRAINED_MODEL = (
    YOLO_RUNS_DIR / "yolov8n_improved_801010_gpu" / "weights" / "best.pt"
)
MANUAL_PREDICT_DIR = ROOT / "runs" / "predict_manual"
