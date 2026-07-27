from ultralytics import YOLO

def main():
    print("Initializing YOLOv8-DINOv3 Model...")
    yaml_config = "yolov8-dinov3.yaml"
    imgsz = 640
    
    # Initialize the model from the custom architecture YAML
    model = YOLO(yaml_config)
    
    print("\nStarting training...")
    # Train the model. 
    # Replace 'coco8.yaml' with your custom dataset YAML path.
    results = model.train(
        data="coco8.yaml",    # Path to dataset configuration
        epochs=100,           # Number of epochs
        imgsz=imgsz,          # Image size (640 for DINOv3)
        batch=16,             # Batch size
        device=0,             # GPU id (use '' for CPU)
        project="DINOV3_Runs",# Save directory for results
        name="train_experiment",
        freeze=["0.backbone"],# Freeze ONLY the DINO backbone (keeps projection layers trainable)
        amp=True,             # Re-enabled AMP (FP32 Gram matrix fix prevents overflow)
        lr0=0.001             # Lower learning rate (0.01 default is too high for these features)
    )
    print("\nTraining Complete!")

if __name__ == "__main__":
    main()
