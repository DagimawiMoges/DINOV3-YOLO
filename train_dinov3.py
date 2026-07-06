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
        name="train_experiment",
        freeze=["0.backbone"],# Freeze ONLY the DINOv3 backbone (keeps projection layers trainable)
        amp=False,            # Disable Mixed Precision (prevents FP16 overflow with DINO features)
        lr0=0.001             # Lower learning rate (0.01 default is too high for these features)
    )
    print("\nTraining Complete!")

if __name__ == "__main__":
    main()
