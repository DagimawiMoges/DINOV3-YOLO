import argparse
import torch
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Run inference with YOLOv8-DINOv3 model.")
    parser.add_argument("--weights", type=str, default="yolov8-dinov3.yaml", help="Path to model architecture or trained weights")
    parser.add_argument("--source", type=str, required=True, help="Path to the image or video to predict on")
    args = parser.parse_args()
    
    weights_path = args.weights
    source = args.source
    
    print(f"Loading model from: {weights_path}")
    try:
        model = YOLO(weights_path)
    except FileNotFoundError:
        print(f"Weights file not found at {weights_path}. Please update the path.")
        return
        
    print(f"Running prediction on: {source}")
    # We pass imgsz=640 (multiple of 32) required for DINOv3 patch16 backbone alignment.
    results = model.predict(source=source, imgsz=640, save=True, show=False)
    
    print("\nPrediction complete! Results saved to the 'runs/detect/predict' directory.")

if __name__ == "__main__":
    main()
