import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import IMPROVED_DATA_YAML, YOLO_RUNS_DIR
from train_final_project import RUN_CONFIGS


def evaluate(run_key: str):
    config = RUN_CONFIGS[run_key]
    model_path = YOLO_RUNS_DIR / config["name"] / "weights" / "best.pt"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    eval_name = f"{config['name']}_eval"

    metrics = model.val(
        data=str(IMPROVED_DATA_YAML),
        split="test",
        imgsz=config["imgsz"],
        batch=config["batch"],
        device=0,
        project=str(YOLO_RUNS_DIR),
        name=eval_name,
        exist_ok=True,
    )

    print("\nEvaluation complete")
    print(f"Run: {run_key}")
    print(f"Model: {model_path}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

    names = metrics.names if hasattr(metrics, "names") else model.names
    print("\nPer-class metrics")
    print("=================")
    for class_id, class_name in names.items():
        class_index = int(class_id)
        precision = metrics.box.p[class_index]
        recall = metrics.box.r[class_index]
        map50 = metrics.box.ap50[class_index]
        map5095 = metrics.box.ap[class_index]
        print(
            f"{class_name}: "
            f"P={precision:.4f}, R={recall:.4f}, "
            f"mAP@0.5={map50:.4f}, mAP@0.5:0.95={map5095:.4f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=sorted(RUN_CONFIGS))
    args = parser.parse_args()
    evaluate(args.run)


if __name__ == "__main__":
    main()
