import torch
from ultralytics import YOLO

def test_dinov3_yolo():
    print("Initializing YOLOv8-DINOv3 Model...")
    # Initialize the model with the custom YAML configuration
    model = YOLO("yolov8-dinov3.yaml")
    
    # Switch to eval mode
    model.model.eval()
    
    print("\nModel initialization successful. Model summary:")
    model.info(detailed=False)
    
    # Create a dummy tensor (Batch Size, Channels, Height, Width)
    dummy_input = torch.randn(1, 3, 640, 640)
    
    print(f"\nPassing dummy tensor of shape {dummy_input.shape} through the model...")
    with torch.no_grad():
        preds = model.model(dummy_input)
        
    print("\nInference successful! Verifying output shapes:")
    if isinstance(preds, (list, tuple)):
        for i, pred in enumerate(preds):
            print(f"Output {i} shape: {pred.shape}")
    else:
        print(f"Final output shape: {preds.shape}")

if __name__ == "__main__":
    test_dinov3_yolo()
