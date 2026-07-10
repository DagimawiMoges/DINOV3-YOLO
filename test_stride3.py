from ultralytics import YOLO
try:
    import torch
    torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False)
except Exception:
    pass
model = YOLO('yolov8-dinov3.yaml')
print(f"Max stride: {model.model.stride.max()}")
print(f"All strides: {model.model.stride}")
