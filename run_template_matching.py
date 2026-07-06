import argparse
import cv2
import yaml
from ultralytics import YOLO
from template_matcher import TemplateMatcher

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def main():
    # --- CONFIGURATION (Edit these for your Colab environment) ---
    REF_IMAGE_PATH = "path/to/your/reference_image.jpg"
    SCENE_IMAGE_PATH = "path/to/your/scene_image.jpg"
    CONFIG_PATH = "template_config.yaml"
    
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
        # remove() returns an RGBA image where the background is transparent.
        # We convert it back to RGB, which typically makes the transparent background black.
        rgba_img = remove(ref_img)
        ref_img = cv2.cvtColor(rgba_img, cv2.COLOR_RGBA2RGB)
    except ImportError:
        print("Warning: 'rembg' is not installed. Please run '!pip install rembg' in Colab to enable background removal.")
        print("Proceeding without background removal...")

    scene_img = cv2.imread(SCENE_IMAGE_PATH)
    if scene_img is None:
        print(f"Error: Could not load scene image at {SCENE_IMAGE_PATH}")
        return
    scene_img = cv2.cvtColor(scene_img, cv2.COLOR_BGR2RGB)

    print("Loading configuration...")
    config = load_config(CONFIG_PATH)
    
    print("\nInitializing YOLOv8-DINOv3 Model...")
    model = YOLO(config['model']['yolo_weights'])
    model.model.eval()
    
    # Extract DINOv3 backbone
    backbone = model.model.model[0]
    
    print("\nInitializing TemplateMatcher...")
    matcher = TemplateMatcher(backbone, config)
    
    print("\nRegistering reference object...")
    # object_id is arbitrarily set to 1
    matcher.add_reference([ref_img], object_id=1)
    
    print("\nRunning template matching on scene image...")
    # If save path is provided, pass it to matcher; otherwise just visualize
    
    detections = matcher.match(scene_img, save_path=SAVE_PATH, visualize=VISUALIZE)
    
    print("\nMatching complete. Detections found:")
    if not detections:
        print("No matches found above the confidence threshold.")
    else:
        for det in detections:
            print(f"Object {det.object_id} - Confidence: {det.confidence:.2f} at ({det.x_center:.1f}, {det.y_center:.1f})")

if __name__ == "__main__":
    main()
