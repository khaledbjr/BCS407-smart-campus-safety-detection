import shutil
import random
from pathlib import Path
import sys

import yaml

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import ROOT


RAW_DIR = ROOT / "datasets_raw"
OUTPUT_DIR = ROOT / "dataset_improved"

FINAL_CLASSES = {
    "wet_floor_sign": 0,
    "emergency_exit_sign": 1,
    "fire_alarm": 2,
}

DATASETS = [
    ("WetFloor", "wetfloor"),
    ("ExitSigns", "exitsigns"),
    ("FireAlarm", "firealarm"),
    ("ExitSignsSelected", "exitsigns_selected"),
    ("FireAlarmSelected", "firealarm_selected"),
]

SPLIT_RATIOS = {
    "train": 0.80,
    "val": 0.10,
    "test": 0.10,
}

RANDOM_SEED = 407

CLASS_NAME_MAP = {
    # Wet floor signs
    "wet_floor_sign": "wet_floor_sign",
    "wet floor sign": "wet_floor_sign",
    "wet-floor-sign": "wet_floor_sign",
    "wet floor": "wet_floor_sign",
    "wet-floor": "wet_floor_sign",

    # Emergency exit signs
    "exit-sign": "emergency_exit_sign",
    "exit sign": "emergency_exit_sign",
    "exit": "emergency_exit_sign",
    "emergency exit sign": "emergency_exit_sign",
    "emergency_exit_sign": "emergency_exit_sign",
    "emergency exit indicator light": "emergency_exit_sign",
    "emergencyligh": "emergency_exit_sign",
    "emergency light": "emergency_exit_sign",
    "left exit": "emergency_exit_sign",
    "right exit": "emergency_exit_sign",

    # Fire alarm devices
    "fire alarm": "fire_alarm",
    "fire_alarm": "fire_alarm",
    "fire-alarm": "fire_alarm",
    "fire alarm call point": "fire_alarm",
    "fire alarm pull station": "fire_alarm",
    "alarm_activator": "fire_alarm",
}


def ensure_output_dirs():
    for split in ["train", "val", "test"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def clear_output_dirs():
    if not OUTPUT_DIR.exists():
        return

    for split in ["train", "val", "test"]:
        img_dir = OUTPUT_DIR / "images" / split
        lbl_dir = OUTPUT_DIR / "labels" / split

        for file_path in img_dir.glob("*"):
            if file_path.is_file():
                file_path.unlink()

        for file_path in lbl_dir.glob("*"):
            if file_path.is_file():
                file_path.unlink()

    labels_dir = OUTPUT_DIR / "labels"
    if labels_dir.exists():
        for cache_file in labels_dir.glob("*.cache"):
            cache_file.unlink()


def parse_yaml_names(yaml_path: Path):
    with yaml_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data.get("names", {})
    parsed = {}

    if isinstance(names, dict):
        for key, value in names.items():
            parsed[int(key)] = str(value).strip()
    elif isinstance(names, list):
        for index, value in enumerate(names):
            parsed[index] = str(value).strip()

    return parsed


def find_yaml_file(dataset_dir: Path):
    for yaml_file in dataset_dir.glob("*.yaml"):
        return yaml_file
    return None


def get_split_folder(dataset_dir: Path, split: str):
    candidates = ["valid", "val"] if split == "val" else [split]
    for candidate in candidates:
        folder = dataset_dir / candidate
        if folder.exists():
            return folder
    return None


def get_image_and_label_dirs(split_folder: Path):
    img_dir = split_folder / "images"
    lbl_dir = split_folder / "labels"
    if img_dir.exists() and lbl_dir.exists():
        return img_dir, lbl_dir
    return None, None


def remap_label_lines(src_label_path: Path, raw_names: dict):
    output_lines = []

    with src_label_path.open("r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue

        raw_class_id = int(parts[0])
        bbox = parts[1:5]
        raw_class_name = raw_names.get(raw_class_id, "").strip().lower()
        mapped_name = CLASS_NAME_MAP.get(raw_class_name)

        if mapped_name is None:
            continue

        final_id = FINAL_CLASSES[mapped_name]
        output_lines.append(" ".join([str(final_id)] + bbox))

    return output_lines


def collect_dataset_entries(dataset_name: str, prefix: str):
    dataset_dir = RAW_DIR / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Missing folder: {dataset_dir}")

    yaml_file = find_yaml_file(dataset_dir)
    if yaml_file is None:
        raise FileNotFoundError(f"No YAML file found in {dataset_dir}")

    raw_names = parse_yaml_names(yaml_file)

    print(f"\nProcessing: {dataset_name}")
    print(f"Class map found: {raw_names}")

    entries = []

    for split in ["train", "val", "test"]:
        split_folder = get_split_folder(dataset_dir, split)
        if split_folder is None:
            print(f"  {split}: folder not found, skipping")
            continue

        img_dir, lbl_dir = get_image_and_label_dirs(split_folder)
        if img_dir is None or lbl_dir is None:
            print(f"  {split}: images/labels folders not found, skipping")
            continue

        image_files = []
        for pattern in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
            image_files.extend(img_dir.glob(pattern))

        collected = 0
        skipped = 0

        for img_path in image_files:
            stem = img_path.stem
            src_label = lbl_dir / f"{stem}.txt"
            if not src_label.exists():
                skipped += 1
                continue

            new_stem = f"{prefix}_{stem}"
            output_lines = remap_label_lines(src_label, raw_names)

            if not output_lines:
                skipped += 1
                continue

            entries.append({
                "image_path": img_path,
                "new_stem": new_stem,
                "label_lines": output_lines,
            })
            collected += 1

        print(f"  {split}: collected {collected}, skipped {skipped}")

    return entries


def split_entries(entries):
    shuffled = entries[:]
    random.Random(RANDOM_SEED).shuffle(shuffled)

    total = len(shuffled)
    train_count = round(total * SPLIT_RATIOS["train"])
    val_count = round(total * SPLIT_RATIOS["val"])

    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count:train_count + val_count],
        "test": shuffled[train_count + val_count:],
    }


def write_entries(split_map):
    for split, entries in split_map.items():
        for entry in entries:
            img_path = entry["image_path"]
            new_stem = entry["new_stem"]
            dst_img = OUTPUT_DIR / "images" / split / f"{new_stem}{img_path.suffix.lower()}"
            dst_lbl = OUTPUT_DIR / "labels" / split / f"{new_stem}.txt"

            shutil.copy2(img_path, dst_img)

            with dst_lbl.open("w", encoding="utf-8") as file:
                for line in entry["label_lines"]:
                    file.write(line + "\n")

        print(f"{split}: wrote {len(entries)} images")


def print_class_counts(split_map):
    class_names = {value: key for key, value in FINAL_CLASSES.items()}

    print("\nFinal split summary")
    for split, entries in split_map.items():
        counts = {class_id: 0 for class_id in FINAL_CLASSES.values()}

        for entry in entries:
            for line in entry["label_lines"]:
                class_id = int(line.split()[0])
                counts[class_id] += 1

        total_instances = sum(counts.values())
        print(f"{split}: {len(entries)} images, {total_instances} objects")
        for class_id, count in counts.items():
            print(f"  {class_names[class_id]}: {count}")


def write_data_yaml():
    text = """path: dataset_improved
train: images/train
val: images/val
test: images/test

names:
  0: wet_floor_sign
  1: emergency_exit_sign
  2: fire_alarm
"""
    with (OUTPUT_DIR / "data.yaml").open("w", encoding="utf-8") as file:
        file.write(text)


def main():
    ensure_output_dirs()
    clear_output_dirs()

    all_entries = []
    for dataset_name, prefix in DATASETS:
        all_entries.extend(collect_dataset_entries(dataset_name, prefix))

    split_map = split_entries(all_entries)
    write_entries(split_map)
    print_class_counts(split_map)

    write_data_yaml()
    print("\nDone. Improved merged dataset created in dataset_improved/ with global 80/10/10 split.")


if __name__ == "__main__":
    main()
