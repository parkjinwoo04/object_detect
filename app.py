from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


MODEL_NAME = "yolov8n.pt"


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box_xyxy: Tuple[int, int, int, int]  # x1, y1, x2, y2


@st.cache_resource(show_spinner=False)
def load_model() -> YOLO:
    # Ultralytics auto-downloads the weights on first run.
    model = YOLO(MODEL_NAME)
    return model


def preprocess_image(pil_img: Image.Image, max_side: int = 1024) -> np.ndarray:
    """
    Convert PIL image to BGR uint8 numpy image and resize (preserving aspect ratio)
    to improve CPU inference latency.
    """
    pil_img = pil_img.convert("RGB")
    img = np.array(pil_img)  # RGB
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img


def run_detection(model: YOLO, bgr_img: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> List[Detection]:
    """
    Run YOLOv8 inference on CPU and return structured detections.
    """
    results = model.predict(
        source=bgr_img,
        device="cpu",
        conf=conf,
        iou=iou,
        verbose=False,
    )

    if not results:
        return []

    r0 = results[0]
    names: Dict[int, str] = getattr(r0, "names", {}) or {}
    boxes = getattr(r0, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()

    dets: List[Detection] = []
    for (x1, y1, x2, y2), c, p in zip(xyxy, cls, confs, strict=False):
        label = names.get(int(c), str(int(c)))
        dets.append(
            Detection(
                label=label,
                confidence=float(p),
                box_xyxy=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            )
        )
    return dets


def draw_boxes(bgr_img: np.ndarray, dets: List[Detection]) -> np.ndarray:
    """
    Draw bounding boxes + labels on BGR image.
    """
    out = bgr_img.copy()
    for d in dets:
        x1, y1, x2, y2 = d.box_xyxy
        color = (0, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"{d.label} {d.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_text = max(0, y1 - th - baseline - 6)
        cv2.rectangle(out, (x1, y_text), (x1 + tw + 8, y_text + th + baseline + 6), color, -1)
        cv2.putText(out, label, (x1 + 4, y_text + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out


def _to_pil_from_bgr(bgr_img: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def display_results(original_pil: Image.Image, annotated_bgr: np.ndarray, dets: List[Detection]) -> None:
    st.subheader("Results")

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.caption("Input image")
        st.image(original_pil, use_container_width=True)
    with col2:
        st.caption("Detections (YOLOv8)")
        st.image(_to_pil_from_bgr(annotated_bgr), use_container_width=True)

    st.subheader("Detected objects")
    if not dets:
        st.info("No objects detected. Try increasing brightness or lowering the confidence threshold.")
        return

    counts = Counter([d.label for d in dets])
    st.write("**Object count:**", dict(counts))

    items = [
        {
            "label": d.label,
            "confidence": round(d.confidence, 4),
            "x1": d.box_xyxy[0],
            "y1": d.box_xyxy[1],
            "x2": d.box_xyxy[2],
            "y2": d.box_xyxy[3],
        }
        for d in sorted(dets, key=lambda x: x.confidence, reverse=True)
    ]
    st.dataframe(items, use_container_width=True, hide_index=True)


def _load_input_image() -> Image.Image | None:
    st.subheader("Input")
    st.write("Use your phone camera or upload an image file.")

    cam = st.camera_input("Capture a photo")
    up = st.file_uploader("Or upload an image", type=["jpg", "jpeg", "png", "webp"])

    data = None
    if cam is not None:
        data = cam.getvalue()
    elif up is not None:
        data = up.getvalue()

    if not data:
        return None

    import io

    return Image.open(io.BytesIO(data))


def main() -> None:
    st.set_page_config(page_title="Mobile Object Detection (YOLOv8)", layout="wide")

    st.title("Mobile Object Detection App")
    st.write(
        "Capture an image from your smartphone (camera input) or upload a file. "
        "This app runs **YOLOv8n** on **CPU** and draws bounding boxes with labels and confidence scores."
    )

    with st.sidebar:
        st.header("Settings")
        conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
        iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05)
        max_side = st.selectbox("Max image side (resize)", [640, 768, 1024, 1280], index=2)

        st.divider()
        st.caption("Model")
        st.code(MODEL_NAME)

    pil_img = _load_input_image()
    if pil_img is None:
        st.warning("Add an image to start detection.")
        return

    st.subheader("Run")
    run = st.button("Detect objects", type="primary", use_container_width=True)
    if not run:
        st.stop()

    with st.spinner("Loading model (first run may download weights)..."):
        model = load_model()

    bgr = preprocess_image(pil_img, max_side=max_side)

    with st.spinner("Running inference on CPU..."):
        dets = run_detection(model, bgr, conf=conf, iou=iou)

    annotated = draw_boxes(bgr, dets)
    display_results(pil_img, annotated, dets)

    # Optional extension: simple "AI explanation"
    with st.expander("AI explanation (optional)", expanded=False):
        if dets:
            top = sorted(dets, key=lambda x: x.confidence, reverse=True)[:5]
            summary = ", ".join([f"{d.label} ({d.confidence:.2f})" for d in top])
            st.write(f"The model found {len(dets)} object(s). Highest-confidence: {summary}.")
        else:
            st.write("No detections were returned at the current thresholds.")


if __name__ == "__main__":
    main()
