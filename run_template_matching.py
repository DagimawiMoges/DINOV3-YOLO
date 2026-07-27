import argparse
import cv2
from ultralytics import YOLO
from template_matching import TemplateMatcher, TemplateMatcherConfig


def main():
    # --- CONFIGURATION (Edit these for your environment) ---
    REF_IMAGE_PATH = "path/to/your/reference_image.jpg"
    SCENE_IMAGE_PATH = "path/to/your/scene_image.jpg"
    YOLO_WEIGHTS = "yolov8-dinov3.yaml"
    
    # Set to True if you want matplotlib to display the image inline in Colab, 
    # or set a string path like "result.png" to save it instead.
    SAVE_PATH = None 
    VISUALIZE = True
    # -------------------------------------------------------------

    # Load images
    ref_img = cv2.imread(REF_IMAGE_PATH)
    if ref_img is None:
        print(f"Error: Could not load reference image at {REF_IMAGE_PATH}")
        return
    ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    
    print("Removing background from reference image using rembg...")
    try:
        from rembg import remove
        rgba_img = remove(ref_img)
        ref_img = cv2.cvtColor(rgba_img, cv2.COLOR_RGBA2RGB)
    except ImportError:
        print("Warning: 'rembg' is not installed. Please install it to enable background removal.")
        print("Proceeding without background removal...")

    scene_img = cv2.imread(SCENE_IMAGE_PATH)
    if scene_img is None:
        print(f"Error: Could not load scene image at {SCENE_IMAGE_PATH}")
        return
    scene_img = cv2.cvtColor(scene_img, cv2.COLOR_BGR2RGB)

    print("Initializing standalone TemplateMatcherConfig...")
    config = TemplateMatcherConfig(min_confidence=0.25)
    
    print("\nInitializing YOLOv8-DINOv3 Model...")
    model = YOLO(YOLO_WEIGHTS)
    model.model.eval()
    
    # Extract DINOv3 backbone
    backbone = model.model.model[0]
    
    print("\nInitializing TemplateMatcher...")
    matcher = TemplateMatcher(backbone, config=config)
    
    print("\nRegistering reference object...")
    matcher.add_reference([ref_img], object_id=1)
    
    print("\nRunning template matching on scene image...")
    detections = matcher.match(scene_img, save_path=SAVE_PATH, visualize=VISUALIZE)
    
    print("\nMatching complete. Detections found:")
    if not detections:
        print("No matches found above the confidence threshold.")
    else:
        for det in detections:
            print(f"Object {det.object_id} - Confidence: {det.confidence:.2f} at ({det.x_center:.1f}, {det.y_center:.1f})")


if __name__ == "__main__":
    main()
