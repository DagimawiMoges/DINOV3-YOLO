import cv2
import numpy as np
import torch
from ultralytics import YOLO
from template_matching import TemplateMatcher, TemplateMatcherConfig


def main():
    print("Initializing standalone TemplateMatcherConfig...")
    config = TemplateMatcherConfig()
    
    print("\nInitializing YOLOv8-DINOv3 Model...")
    model = YOLO("yolov8-dinov3.yaml")
    model.model.eval()
    
    print("\nExtracting DINOv3 backbone...")
    backbone = model.model.model[0]
    
    print("\nInitializing TemplateMatcher...")
    matcher = TemplateMatcher(backbone, config=config)
    
    print("\nTemplateMatcher initialized successfully!")
    print("To run template matching on real images, use matcher.add_reference([reference_image]) and matcher.match(query_image).")
    
    # Create dummy images for demonstration
    dummy_reference = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    dummy_query = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    print("\nRegistering a dummy reference object...")
    matcher.add_reference([dummy_reference], object_id=1)
    print("add_reference completed!")
    
    print("\nRunning template matching on dummy query image...")
    detections = matcher.match(dummy_query, visualize=False)
    
    print("\nMatching complete. Detections found:")
    for det in detections:
         print(f"Object {det.object_id} - Confidence: {det.confidence:.2f} at ({det.x_center:.1f}, {det.y_center:.1f})")


if __name__ == "__main__":
    main()
