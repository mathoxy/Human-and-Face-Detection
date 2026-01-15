# Human Detection System with YOLOv8 & MTCNN

Real-time person and face detection using YOLOv8 for body detection and MTCNN for facial detection.

**Authors**: Taha Bachir El Bouhali, BLENOUME Mathias, Ahmed Taha Ouahidi  \
**Organization**: ENSAM Rabat, Mohammed V University \
**Date**: December 2025

## Table of Contents
- [Features](#features)
- [configuration](#configuration)
- [Usage Examples](#usage-examples)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)


## Features
- Dual-model detection (YOLOv8 + MTCNN)
- Real-time video processing
- GPU acceleration support
- Configurable detection parameters
- Video/image output saving
- FPS monitoring

## Configuration

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run with webcam (default)
```bash
python main.py
```

## Configuration

```python
config = {
    "capture_source": 0,           # 0=webcam, 'video.mp4'=file
    "yolo_model": "yolov8n.pt",    # Model size: n, s, m, l, x
    "yolo_conf": 0.5,              # Confidence threshold
    "min_face_size": 40,           # Minimum face pixel size
    "use_gpu": True,               # Auto-detects CUDA
    "save_output": False,          # Save processed video
    "display": True,               # Show real-time display
}
```

## Usage Examples

### 1. Webcam Detection
```python
from main import HumanDetectorSystem
system = HumanDetectorSystem({"capture_source": 0})
system.run()  # Press 'q' to quit
```

### 2. Video File Processing
```python
config = {
    "capture_source": "input.mp4",
    "save_output": True,
    "output_path": "processed.avi"
}
system = HumanDetectorSystem(config)
system.run()
```

### 3. Single Image Processing
```python
system = HumanDetectorSystem({"display": False})
system.process_image("test.jpg")
```

## Limitations

- MTCNN slower on CPU with multiple faces
- Small faces (<40px) may be missed
- Heavy occlusion reduces accuracy
- Profile faces less reliable

## Future Improvements
- Add DeepSORT for tracking
- Support RTSP streams
- Web interface with Streamlit
- Docker containerization

## Ethical Use
For educational/research purposes only. Respect privacy laws and obtain consent when recording.

## 📄 License
MIT License