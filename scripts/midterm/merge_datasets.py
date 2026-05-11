import shutil
from pathlib import Path
import yaml
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import ROOT

RAW_DIR = ROOT / "datasets_raw"
OUTPUT_DIR = ROOT / "dataset"

FINAL_CLASSES = {
    "wet_floor_sign": 0,
    "emergency_exit_sign": 1,
    "fire_alarm": 2,
}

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
}

def ensure_output_dirs():
    for split in ["train", "val", "test"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

def clear_output_dirs():
    for split in ["train", "val", "test"]:
        img_dir = OUTPUT_DIR / "images" / split
        lbl_dir = OUTPUT_DIR / "labels" / split

        for f in img_dir.glob("*"):
            if f.is_file():
                f.unlink()

        for f in lbl_dir.glob("*"):
            if f.is_file():
                f.unlink()

    for cache_file in (OUTPUT_DIR / "labels").glob("*.cache"):
        cache_file.unlink()

def parse_yaml_names(yaml_path: Path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data.get("names", {})
    parsed = {}

    if isinstance(names, dict):
        for k, v in names.items():
            parsed[int(k)] = str(v).strip()
    elif isinstance(names, list):
        for i, v in enumerate(names):
            parsed[i] = str(v).strip()

    return parsed

def find_yaml_file(dataset_dir: Path):
    for f in dataset_dir.glob("*.yaml"):
        return f
    return None

def get_split_folder(dataset_dir: Path, split: str):
    candidates = []
    if split == "val":
        candidates = ["valid", "val"]
    else:
        candidates = [split]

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

def remap_label_file(src_label_path: Path, dst_label_path: Path, raw_names: dict):
    output_lines = []

    with open(src_label_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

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

    if output_lines:
        with open(dst_label_path, "w", encoding="utf-8") as f:
            for line in output_lines:
                f.write(line + "\n")
        return True

    return False

def process_dataset(dataset_name: str, prefix: str):
    dataset_dir = RAW_DIR / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Missing folder: {dataset_dir}")

    yaml_file = find_yaml_file(dataset_dir)
    if yaml_file is None:
        raise FileNotFoundError(f"No YAML file found in {dataset_dir}")

    raw_names = parse_yaml_names(yaml_file)

    print(f"\nProcessing: {dataset_name}")
    print(f"Class map found: {raw_names}")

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
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
            image_files.extend(img_dir.glob(ext))

        copied = 0
        skipped = 0

        for img_path in image_files:
            stem = img_path.stem
            src_label = lbl_dir / f"{stem}.txt"
            if not src_label.exists():
                skipped += 1
                continue

            new_stem = f"{prefix}_{stem}"
            dst_img = OUTPUT_DIR / "images" / split / f"{new_stem}{img_path.suffix.lower()}"
            dst_lbl = OUTPUT_DIR / "labels" / split / f"{new_stem}.txt"

            label_written = remap_label_file(src_label, dst_lbl, raw_names)

            if label_written:
                shutil.copy2(img_path, dst_img)
                copied += 1
            else:
                skipped += 1

        print(f"  {split}: copied {copied}, skipped {skipped}")

def write_data_yaml():
    text = """path: dataset
train: images/train
val: images/val
test: images/test

names:
  0: wet_floor_sign
  1: emergency_exit_sign
  2: fire_alarm
"""
    with open(OUTPUT_DIR / "data.yaml", "w", encoding="utf-8") as f:
        f.write(text)

def main():
    ensure_output_dirs()
    clear_output_dirs()

    process_dataset("WetFloor", "wetfloor")
    process_dataset("ExitSigns", "exitsigns")
    process_dataset("FireAlarm", "firealarm")

    write_data_yaml()
    print("\nDone. Merged dataset created in dataset/")

if __name__ == "__main__":
    main()
