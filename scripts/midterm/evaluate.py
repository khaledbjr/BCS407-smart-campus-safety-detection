from ultralytics import YOLO
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import DATA_YAML, DEFAULT_TRAINED_MODEL, SAFETY_EVAL_RUN_NAME, YOLO_RUNS_DIR

def main():
    model_path = DEFAULT_TRAINED_MODEL

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=416,
        batch=8,
        device="cpu",
        project=str(YOLO_RUNS_DIR),
        name=SAFETY_EVAL_RUN_NAME,
        exist_ok=True
    )

    print("\nEvaluation complete")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

if __name__ == "__main__":
    main()
