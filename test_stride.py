from ultralytics import YOLO
model = YOLO('yolov8-dinov2.yaml')
print(f"Max stride: {model.model.stride.max()}")
print(f"All strides: {model.model.stride}")
