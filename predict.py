import argparse
import torch
from ultralytics import YOLO

# Pre-load DINOv2 into the environment so YOLO can successfully unpickle the backbone
try:
    torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False)
except Exception:
    pass

def main():
    parser = argparse.ArgumentParser(description="Run inference with YOLOv8-DINO model.")
    parser.add_argument("--weights", type=str, default="/home/dagi/Downloads/best.pt", help="Path to trained model weights")
    parser.add_argument("--source", type=str, required=True, help="Path to the image or video to predict on")
    args = parser.parse_args()
    
    weights_path = args.weights
    source = args.source
    
    print(f"Loading trained model from: {weights_path}")
    # YOLO handles loading the custom DINOv2/v3 architecture automatically 
    # from the architecture definition saved inside the .pt file!
    try:
        model = YOLO(weights_path)
    except FileNotFoundError:
        print(f"Weights file not found at {weights_path}. Please update the path.")
        return
        
    print(f"Running prediction on: {source}")
    # We pass imgsz=616 specifically to ensure dimensions are padded to multiples of 28
    # which is required for the DINOv2 patch14 backbone alignment.
    results = model.predict(source=source, imgsz=616, save=True, show=False)
    
    print("\nPrediction complete! Results saved to the 'runs/detect/predict' directory.")

if __name__ == "__main__":
    main()
