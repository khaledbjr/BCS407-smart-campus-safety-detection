import base64
import io
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import FINAL_TRAINED_MODEL, ROOT


WEB_DIR = ROOT / "web_app"
TEMPLATE_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

CLASS_COLORS = {
    0: (47, 128, 237),
    1: (33, 166, 122),
    2: (242, 184, 75),
}

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR),
)

model = YOLO(str(FINAL_TRAINED_MODEL))


def image_to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def label_font(image):
    size = max(18, min(34, round(max(image.size) / 55)))
    for font_name in ("arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_label(draw, x1, y1, text, color, image):
    font = label_font(image)
    pad_x = max(8, round(max(image.size) / 280))
    pad_y = max(5, round(max(image.size) / 460))
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]

    x1 = int(x1)
    y1 = int(y1)
    y = max(0, y1 - text_h - pad_y * 2)
    box = [x1, y, x1 + text_w + pad_x * 2, y + text_h + pad_y * 2]

    draw.rectangle(box, fill=color)
    draw.text((box[0] + pad_x, box[1] + pad_y), text, fill=(8, 13, 20), font=font)


def annotate_image(image, result):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    line_width = max(4, round(max(output.size) / 420))
    detections = []

    if result.boxes is None:
        return output, detections

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        class_name = model.names[cls_id]
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        draw_label(draw, x1, y1, f"{class_name} {confidence:.2f}", color, output)

        detections.append(
            {
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "color": f"rgb({color[0]}, {color[1]}, {color[2]})",
            }
        )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return output, detections


@app.get("/")
def index():
    classes = [
        {
            "id": class_id,
            "name": name,
            "color": f"rgb({CLASS_COLORS[class_id][0]}, {CLASS_COLORS[class_id][1]}, {CLASS_COLORS[class_id][2]})",
        }
        for class_id, name in model.names.items()
    ]
    return render_template("index.html", classes=classes)


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file was uploaded."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "No image file was selected."}), 400

    try:
        confidence = float(request.form.get("confidence", 0.25))
    except ValueError:
        confidence = 0.25

    confidence = min(max(confidence, 0.05), 0.90)

    try:
        original = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "The uploaded file could not be read as an image."}), 400

    results = model.predict(source=original, conf=confidence, imgsz=640, device="cpu", verbose=False)
    annotated, detections = annotate_image(original, results[0])

    return jsonify(
        {
            "filename": os.path.basename(file.filename),
            "width": original.width,
            "height": original.height,
            "confidence": confidence,
            "count": len(detections),
            "detections": detections,
            "original": image_to_data_url(original),
            "annotated": image_to_data_url(annotated),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
