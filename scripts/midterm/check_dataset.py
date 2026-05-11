from pathlib import Path
from collections import Counter
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import ROOT

def count_files(folder: Path):
    if not folder.exists():
        return 0
    return len([f for f in folder.iterdir() if f.is_file()])

def main():
    base = ROOT / "dataset"
    splits = ["train", "val", "test"]

    print("DATASET CHECK")
    print("=============")

    for split in splits:
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split

        img_count = count_files(img_dir)
        lbl_count = count_files(lbl_dir)

        print(f"\n{split.upper()}")
        print(f"Images: {img_count}")
        print(f"Labels: {lbl_count}")

    label_counter = Counter()

    all_label_files = []
    for split in splits:
        all_label_files.extend(list((base / "labels" / split).glob("*.txt")))

    for label_file in all_label_files:
        with open(label_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                label_counter[class_id] += 1

    print("\nCLASS INSTANCE COUNTS")
    print("=====================")
    class_names = {
        0: "wet_floor_sign",
        1: "emergency_exit_sign",
        2: "fire_alarm",
    }

    for class_id, class_name in class_names.items():
        print(f"{class_name}: {label_counter[class_id]}")

if __name__ == "__main__":
    main()
