import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import IMPROVED_DATA_YAML, YOLO_RUNS_DIR


RUN_CONFIGS = {
    "yolov8n_improved": {
        "model": "yolov8n.pt",
        "name": "yolov8n_improved_801010_gpu",
        "epochs": 30,
        "imgsz": 640,
        "batch": 8,
        "augment": False,
    },
    "yolov8s_improved": {
        "model": "yolov8s.pt",
        "name": "yolov8s_improved_801010_gpu",
        "epochs": 30,
        "imgsz": 640,
        "batch": 8,
        "augment": False,
    },
    "yolov8s_augmented": {
        "model": "yolov8s.pt",
        "name": "yolov8s_augmented_801010_gpu",
        "epochs": 30,
        "imgsz": 640,
        "batch": 8,
        "augment": True,
    },
}


def train(run_key: str):
    config = RUN_CONFIGS[run_key]
    model = YOLO(config["model"])

    train_kwargs = {
        "data": str(IMPROVED_DATA_YAML),
        "epochs": config["epochs"],
        "imgsz": config["imgsz"],
        "batch": config["batch"],
        "device": 0,
        "project": str(YOLO_RUNS_DIR),
        "name": config["name"],
        "exist_ok": True,
        "pretrained": True,
        "patience": 8,
        "workers": 2,
        "verbose": True,
        "seed": 407,
        "deterministic": True,
    }

    if config["augment"]:
        train_kwargs.update(
            {
                "hsv_h": 0.015,
                "hsv_s": 0.7,
                "hsv_v": 0.4,
                "degrees": 5.0,
                "translate": 0.1,
                "scale": 0.5,
                "fliplr": 0.5,
                "mosaic": 1.0,
                "mixup": 0.05,
                "copy_paste": 0.0,
            }
        )

    print(f"Starting run: {run_key}")
    print(f"Config: {config}")
    model.train(**train_kwargs)
    print(f"Finished run: {run_key}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=sorted(RUN_CONFIGS))
    args = parser.parse_args()
    train(args.run)


if __name__ == "__main__":
    main()
