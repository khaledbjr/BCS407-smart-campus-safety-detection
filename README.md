# Smart Campus Object Detection

YOLOv8 object detection project for:

- `wet_floor_sign`
- `emergency_exit_sign`
- `fire_alarm`

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Repository Structure

- `scripts/midterm/`: Project 1 baseline scripts
- `scripts/final/`: final project improved dataset, training, evaluation, and web demo scripts
- `dataset/`: Project 1 merged baseline dataset
- `dataset_improved/`: final project merged 80/10/10 dataset
- `datasets_raw/`: raw baseline datasets plus curated selected additions
- `runs/detect/runs/`: YOLO training and evaluation outputs

## Check Dataset

```powershell
python scripts\midterm\check_dataset.py
```

## Project 1 Baseline Train

```powershell
python scripts\midterm\train.py
```

## Project 1 Baseline Evaluate

```powershell
python scripts\midterm\evaluate.py
```

## Final Project Improved Training

The final project uses `dataset_improved/`, a rebuilt 80/10/10 dataset with added emergency exit sign and fire alarm examples.

```powershell
python scripts\final\merge_datasets_improved.py
python scripts\final\train_final_project.py yolov8n_improved
python scripts\final\evaluate_final_project.py yolov8n_improved
```

Additional experiment runs:

```powershell
python scripts\final\train_final_project.py yolov8s_improved
python scripts\final\evaluate_final_project.py yolov8s_improved

python scripts\final\train_final_project.py yolov8s_augmented
python scripts\final\evaluate_final_project.py yolov8s_augmented
```

## Run Inference On One Image

```powershell
python scripts\midterm\infer_image.py --image "path\to\image.jpg"
```

The Project 1 baseline model path is:

```text
runs/detect/runs/smart_campus_safety_train/weights/best.pt
```

The final improved model used by the web demo is:

```text
runs/detect/runs/yolov8n_improved_801010_gpu/weights/best.pt
```

Training and evaluation outputs are written under:

```text
runs/detect/runs/
```

## Web Demo

```powershell
python scripts\final\web_app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Final Improved Dataset

- Train: 1854 images
- Validation: 232 images
- Test: 231 images
- Total: 2317 images

Classes:

- `wet_floor_sign`
- `emergency_exit_sign`
- `fire_alarm`

Raw datasets used:

- `datasets_raw\WetFloor`
- `datasets_raw\ExitSigns`
- `datasets_raw\FireAlarm`
- `datasets_raw\ExitSignsSelected`
- `datasets_raw\FireAlarmSelected`

## Project 1 Baseline Test Metrics

- Precision: 0.8837
- Recall: 0.8962
- mAP@0.5: 0.8968
- mAP@0.5:0.95: 0.6449

Per-class mAP@0.5:

- `wet_floor_sign`: 0.973
- `emergency_exit_sign`: 0.923
- `fire_alarm`: 0.795

## Final Improved Test Metrics

Best final model: `yolov8n_improved`

- Precision: 0.9319
- Recall: 0.9102
- mAP@0.5: 0.9183
- mAP@0.5:0.95: 0.6779

Per-class metrics:

- `wet_floor_sign`: P=0.9953, R=1.0000, mAP@0.5=0.9950, mAP@0.5:0.95=0.8019
- `emergency_exit_sign`: P=0.8762, R=0.8286, mAP@0.5=0.8452, mAP@0.5:0.95=0.5955
- `fire_alarm`: P=0.9243, R=0.9020, mAP@0.5=0.9145, mAP@0.5:0.95=0.6363
