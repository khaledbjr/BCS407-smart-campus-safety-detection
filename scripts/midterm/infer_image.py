from ultralytics import YOLO
import cv2
import os
import argparse
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import DEFAULT_TRAINED_MODEL, MANUAL_PREDICT_DIR


CLASS_COLORS = {
    0: (0, 0, 255),
    1: (0, 255, 255),
    2: (0, 255, 0),
}


def draw_label(image, x1, y1, text, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    label_y1 = max(0, y1 - th - baseline - 8)
    label_y2 = y1
    cv2.rectangle(image, (x1, label_y1), (x1 + tw + 8, label_y2), color, -1)
    cv2.putText(
        image,
        text,
        (x1 + 4, max(th + 2, y1 - baseline - 4)),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to test image")
    parser.add_argument("--model", type=str, default=str(DEFAULT_TRAINED_MODEL))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", type=str, default=str(MANUAL_PREDICT_DIR / "prediction_clean.jpg"))
    parser.add_argument("--no-show", action="store_true", help="Save the output without opening a display window")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    model = YOLO(str(args.model))

    results = model.predict(
        source=args.image,
        conf=args.conf,
        imgsz=416,
        device="cpu",
        save=False,
        verbose=False
    )

    result = results[0]
    image = cv2.imread(args.image)

    if image is None:
        raise ValueError("Could not read input image.")

    original_h, original_w = image.shape[:2]

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            detection_name = model.names[cls_id]
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            label = f"{detection_name} {conf:.2f}"
            detections.append((detection_name, conf))

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            draw_label(image, x1, y1, label, color)

    # Larger clean black canvas around the image
    top_pad = 40
    side_pad = 50
    bottom_info_height = 170

    canvas_h = original_h + top_pad + bottom_info_height
    canvas_w = original_w + (side_pad * 2)

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Place image onto canvas
    y_start = top_pad
    x_start = side_pad
    canvas[y_start:y_start + original_h, x_start:x_start + original_w] = image

    # Info text
    image_name = os.path.basename(args.image)
    model_name = os.path.basename(args.model)
    image_size_text = f"{original_w} x {original_h}"
    threshold_text = f"{args.conf:.2f}"

    line1 = f"Image: {image_name}"
    line2 = f"Detections: {len(detections)}"
    if detections:
        detection_summary = ", ".join(f"{name} {conf:.2f}" for name, conf in detections[:5])
        if len(detections) > 5:
            detection_summary += f", +{len(detections) - 5} more"
    else:
        detection_summary = "None"
    line3 = f"Classes/Confidence: {detection_summary}"
    line4 = f"Model: {model_name}"
    line5 = f"Image Size: {image_size_text}"
    line6 = f"Threshold: {threshold_text}"

    # Cleaner font, smaller text
    font = cv2.FONT_HERSHEY_DUPLEX
    color = (255, 255, 255)
    title_scale = 0.60
    body_scale = 0.52
    thickness = 1

    text_x = 28
    footer_y = y_start + original_h + 30
    line_gap = 24

    cv2.putText(canvas, line1, (text_x, footer_y), font, title_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line2, (text_x, footer_y + line_gap), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line3, (text_x, footer_y + line_gap * 2), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line4, (text_x, footer_y + line_gap * 3), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line5, (text_x, footer_y + line_gap * 4), font, body_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(canvas, line6, (text_x, footer_y + line_gap * 5), font, body_scale, color, thickness, cv2.LINE_AA)

    # Save output
    output_path = args.output
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(output_path, canvas)

    print(f"Saved annotated image to: {output_path}")
    if not args.no_show:
        cv2.imshow("Prediction", canvas)
        print("Press any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print("\nDetections:")
    print(line1)
    print(line2)
    print(line3)
    print(line4)
    print(line5)
    print(line6)

if __name__ == "__main__":
    main()
