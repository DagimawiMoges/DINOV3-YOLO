import torch
from ultralytics import YOLO

def test_model():
    print("Initializing YOLOv8-DINOv3 Model...")
    yaml_config = "yolov8-dinov3.yaml"
    imgsz = 640
    
    # Initialize the model with the custom YAML configuration
    model = YOLO(yaml_config)
    
    # Switch to eval mode
    model.model.eval()
    
    print("\nModel initialization successful. Model summary:")
    model.info(detailed=False)
    
    # Create a dummy tensor (Batch Size, Channels, Height, Width)
    dummy_input = torch.randn(1, 3, imgsz, imgsz)
    
    print(f"\nPassing dummy tensor of shape {dummy_input.shape} through the model...")
    with torch.no_grad():
        preds = model.model(dummy_input)
        
    print("\nInference successful! Verifying output shapes:")
    if isinstance(preds, (list, tuple)):
        for i, pred in enumerate(preds):
            if hasattr(pred, 'shape'):
                print(f"Output {i} shape: {pred.shape}")
            elif isinstance(pred, list):
                print(f"Output {i} is a list of length {len(pred)}")
            elif isinstance(pred, dict):
                 print(f"Output {i} is a dict with keys: {pred.keys()}")
            else:
                 print(f"Output {i} type: {type(pred)}")
    else:
        if hasattr(preds, 'shape'):
            print(f"Final output shape: {preds.shape}")
        else:
            print(f"Final output type: {type(preds)}")

if __name__ == "__main__":
    test_model()
