# DINOVx Detection and Matching

This repository integrates Meta's DINOv2 and DINOv3 foundation models into the YOLOv8 architecture as robust feature extraction backbones. It is primarily designed for high-resolution aerial object detection, seamless template matching, and long-duration video processing using chunked inference.

## Features

- **Switchable Backbones**: Easily toggle between YOLOv8, DINOv2, and DINOv3 backbones via customized YAML configurations (`yolov8-dinov2.yaml`, `yolov8-dinov3.yaml`).
- **Template Matching Pipeline**: Robust template matching incorporating background removal (`rembg`) for reliable feature tracking and matching across diverse conditions.
- **Chunked Inference for Aerial Video**: Memory-optimized `chunked_inference.py` designed to process long-duration, high-resolution aerial videos without Out-Of-Memory (OOM) errors.
- **Cross-Framework Optimization**: Tooling and scripts prepared for accelerating models via TensorRT for efficient edge deployment.

## Installation

```bash
# Clone the repository
git clone https://github.com/DagimawiMoges/DINOVx_Detection_and_matching.git
cd DINOVx_Detection_and_matching

# Install the required dependencies
pip install -e .
# Alternatively, if a requirements.txt is used:
# pip install -r requirements.txt
```

*(Note: Ensure you have PyTorch installed with appropriate CUDA support for your hardware for optimal performance).*

## Usage

### Training
To train the model using a DINO-backed architecture, use the `train.py` script:
```bash
python train.py
```

### Inference
For standard image or video prediction:
```bash
python predict.py
```

For memory-efficient chunked video inference on large files:
```bash
python chunked_inference.py
```

### Template Matching
To run the template matching module and evaluate similarities:
```bash
python run_template_matching.py
```

## Acknowledgements & Citations

This work builds upon several incredible open-source projects and research papers. We would like to explicitly thank and cite:

### Meta DINOv2
- **DINOv2: Learning Robust Visual Features without Supervision**
  Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Howes, R., Huang, P. Y., Xu, H., Sharma, V., Li, S. W., ... & Bojanowski, P. (2023). 
  [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)

### Meta Vision Transformers (DINOv3 Architecture Base)
- **Vision Transformers and DINO Frameworks** 
  *(Meta AI Research)*. Incorporates architectural improvements built upon the foundations of DINOv1 and DINOv2 self-supervised learning approaches.

### Ultralytics YOLOv8
- **Ultralytics YOLO** 
  Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLO (Version 8.0.0) [Computer software]. 
  [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

---
*Note: This repository is a modified fork of the original Ultralytics repository, specifically tailored for DINO model integration and aerial deployment scenarios.*
