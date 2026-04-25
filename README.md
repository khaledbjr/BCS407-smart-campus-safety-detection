# Smart Campus Object Detection

YOLOv8 object detection project for:

- `wet_floor_sign`
- `emergency_exit_sign`
- `fire_alarm`

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Check Dataset

```powershell
python scripts/check_dataset.py
```

## Train

```powershell
python scripts/train.py
```

## Evaluate

```powershell
python scripts/evaluate.py
```

## Run Inference On One Image

```powershell
python scripts/infer_image.py --image "path\to\image.jpg"
```

The default trained model path is:

```text
runs/detect/runs/smart_campus_safety_train/weights/best.pt
```

Training and evaluation outputs are written under:

```text
runs/detect/runs/
```

## Web Demo

```powershell
python scripts/web_app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Current Dataset

- Train: 1466 images
- Validation: 240 images
- Test: 224 images

Classes:

- `wet_floor_sign`
- `emergency_exit_sign`
- `fire_alarm`

Raw datasets used:

- `datasets_raw\WetFloor`
- `datasets_raw\ExitSigns`
- `datasets_raw\FireAlarm`

## Current Test Metrics

- Precision: 0.8837
- Recall: 0.8962
- mAP@0.5: 0.8968
- mAP@0.5:0.95: 0.6449

Per-class mAP@0.5:

- `wet_floor_sign`: 0.973
- `emergency_exit_sign`: 0.923
- `fire_alarm`: 0.795
