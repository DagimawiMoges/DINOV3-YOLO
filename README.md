# YOLOv8-DINOv3 Aerial Detection & Template Matching

This repository integrates Meta's **DINOv3** foundation model into the YOLOv8 architecture as a robust feature extraction backbone. It is designed for high-resolution aerial object detection, zero-shot multi-scale template matching, and long-duration video processing using chunked inference.

## Features

- **DINOv3 Backbone Integration**: Leverages Meta's DINOv3 Vision Transformer (`facebook/dinov3-vits16-pretrain-lvd1689m`) with Gram Anchoring and multi-scale feature projections ($P_3, P_4, P_5$) directly inside Ultralytics YOLOv8 (`yolov8-dinov3.yaml`).
- **Native Ultralytics Interface**: Object detection and tracking inference rely purely on native Ultralytics workflows and CLI commands without legacy Torch Hub workarounds or wrapper clutter.
- **Standalone Template Matching (`template_matching/`)**: Zero-shot multi-scale FPN template matching modularized into a dedicated Python package with native dataclass configuration (`TemplateMatcherConfig`), removing custom YAML configuration files.
- **Memory-Optimized Video Processing**: Includes `chunked_inference.py` to process multi-minute/hour 4K aerial videos without CUDA Out-Of-Memory (OOM) errors.

## Installation

```bash
# Clone the repository
git clone https://github.com/DagimawiMoges/DINOVx_Detection_and_matching.git
cd DINOVx_Detection_and_matching

# Install in editable mode
pip install -e .
```

## Usage

### Object Detection & Tracking (Native Ultralytics)

You can run detection and tracking directly using native Ultralytics commands:

```bash
# CLI Inference
yolo predict model=yolov8-dinov3.yaml source=your_video.mp4 imgsz=640

# CLI Tracking
yolo track model=yolov8-dinov3.yaml source=your_video.mp4 tracker=botsort.yaml imgsz=640
```

Or via Python using our simplified scripts:
```bash
# Standard prediction
python predict.py --source your_image_or_video.mp4

# Memory-efficient chunked inference for large aerial videos
python chunked_inference.py

# Competition unified inference (Tracking + Ego-Motion + Landing Check)
python tekno_inference.py --source your_video.mp4
```

### Training
To train YOLOv8 with the DINOv3 backbone:
```bash
python train.py
```

### Standalone Template Matching
Run target verification using the new `template_matching` package (configured via Python dataclasses):
```bash
python run_template_matching.py
```
For a quick demonstration on synthetic tensors:
```bash
python demo_template_matching.py
```

## Acknowledgements & Citations

### Meta Vision Transformers (DINOv3 Architecture)
- **Vision Transformers and DINO Frameworks** *(Meta AI Research)*.

### Ultralytics YOLOv8
- **Ultralytics YOLO** 
  Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLO [Computer software]. 
  [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
