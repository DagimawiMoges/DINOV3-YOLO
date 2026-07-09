from ultralytics import YOLO

def main():
    # Path to your trained model weights (e.g. from the DINOV2_Runs/train_experiment/weights/best.pt)
    weights_path = "path/to/your/best.pt"
    
    # Path to the image or video you want to predict on
    source = "path/to/your/image_or_video.jpg"
    
    print(f"Loading trained model from: {weights_path}")
    # YOLO handles loading the custom DINOv2/v3 architecture automatically 
    # from the architecture definition saved inside the .pt file!
    try:
        model = YOLO(weights_path)
    except FileNotFoundError:
        print(f"Weights file not found at {weights_path}. Please update the path.")
        return
        
    print(f"Running prediction on: {source}")
    # Run prediction
    # You can specify imgsz here if you'd like (e.g. 616 for DINOv2 or 640 for DINOv3)
    # But YOLO will generally use the imgsz it was trained with by default.
    results = model.predict(source=source, save=True, show=False)
    
    print("\nPrediction complete! Results saved to the 'runs/detect/predict' directory.")

if __name__ == "__main__":
    main()
