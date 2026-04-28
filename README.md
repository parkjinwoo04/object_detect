# Mobile Object Detection App (Streamlit + YOLOv8)

Streamlit web app for object detection from:

- **Mobile camera input** via `st.camera_input()`
- **Uploaded images** via `st.file_uploader()`

It runs **YOLOv8n** (Ultralytics) on **CPU**, draws **bounding boxes**, and shows **labels / confidence / object counts**.

## Setup

Create/activate a virtual environment (recommended), then install deps:

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

On first run, Ultralytics will automatically download `yolov8n.pt`.

## Features

- **Detection**: YOLOv8 pretrained model (`yolov8n.pt`) on CPU
- **Visualization**: bounding boxes + label + confidence
- **Statistics**: object counts + sortable table of detections
- **Performance**: optional image resize (`Max image side`) to speed up CPU inference

## Files

- `app.py`: Streamlit app (includes `load_model()`, `preprocess_image()`, `run_detection()`, `draw_boxes()`, `display_results()`)
- `requirements.txt`: Python dependencies

## Notes / Extensions (optional)

- AI explanation: included as an expander summary of top detections
- Dangerous object detection: you can flag specific labels (e.g., `knife`, `scissors`) after inference
- Real-time video: switch to `st.video` / WebRTC (heavier)
- Jetson: move inference to GPU / TensorRT when available

