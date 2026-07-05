import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from template_matcher import TemplateMatcher

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def main():
    print("Loading Template Matcher Configuration...")
    config = load_config("template_config.yaml")
    
    print("\nInitializing YOLOv8-DINOv3 Model...")
    # Initialize the model from the custom architecture YAML
    model = YOLO(config['model']['yolo_weights'])
    
    # Switch to eval mode
    model.model.eval()
    
    print("\nExtracting DINOv3 backbone...")
    # In the YOLOv8 architecture, the backbone is the first module in model.model.model
    # Specifically, our custom DINOv3 layer is index 0.
    backbone = model.model.model[0]
    
    print("\nInitializing TemplateMatcher...")
    matcher = TemplateMatcher(backbone, config)
    
    print("\nTemplateMatcher initialized successfully!")
    print("To run template matching on real images, you can use matcher.add_reference([reference_image]) and matcher.match(query_image).")
    
    # Create dummy images for demonstration
    dummy_reference = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    dummy_query = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    print("\nRegistering a dummy reference object...")
    print("Calling add_reference...")
    matcher.add_reference([dummy_reference], object_id=1)
    print("add_reference completed!")
    
    print("\nRunning template matching on dummy query image...")
    detections = matcher.match(dummy_query, visualize=False)
    
    print("\nMatching complete. Detections found:")
    for det in detections:
         print(f"Object {det.object_id} - Confidence: {det.confidence:.2f} at ({det.x_center:.1f}, {det.y_center:.1f})")

if __name__ == "__main__":
    main()
