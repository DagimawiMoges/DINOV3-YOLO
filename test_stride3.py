from ultralytics import YOLO
model = YOLO('yolov8-dinov3.yaml')
print(f"Max stride: {model.model.stride.max()}")
print(f"All strides: {model.model.stride}")
