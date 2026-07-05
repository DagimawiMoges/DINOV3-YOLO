from ultralytics import YOLO

def main():
    print("Initializing Custom YOLOv8-DINOv3 Model...")
    # Initialize the model from the custom architecture YAML
    model = YOLO("yolov8-dinov3.yaml")
    
    print("\nStarting training...")
    # Train the model. 
    # Replace 'coco8.yaml' with your custom dataset YAML path.
    results = model.train(
        data="coco8.yaml",    # Path to dataset configuration
        epochs=100,           # Number of epochs
        imgsz=640,            # Image size
        batch=16,             # Batch size
        device=0,             # GPU id (use '' for CPU)
        project="DINOv3_Runs",# Save directory for results
        name="train_experiment"
    )
    print("\nTraining Complete!")

if __name__ == "__main__":
    main()
