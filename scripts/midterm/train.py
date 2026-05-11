import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import BASE_MODEL, DATA_YAML, SAFETY_TRAIN_RUN_NAME, YOLO_RUNS_DIR

print("train.py started")

def main():
    print("Loading YOLO model...")
    model = YOLO(str(BASE_MODEL))

    print("Starting training...")
    model.train(
        data=str(DATA_YAML),
        epochs=12,
        imgsz=416,
        batch=8,
        device="cpu",
        project=str(YOLO_RUNS_DIR),
        name=SAFETY_TRAIN_RUN_NAME,
        exist_ok=True,
        pretrained=True,
        patience=5,
        workers=2,
        verbose=True
    )

    print("Training finished.")

if __name__ == "__main__":
    main()
