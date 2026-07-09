from ultralytics import YOLO

# Select the model type you want to train: "dinov2" or "dinov3"
MODEL_TYPE = "dinov2"

def main():
    print(f"Initializing Custom YOLOv8-{MODEL_TYPE.upper()} Model...")
    yaml_config = f"yolov8-{MODEL_TYPE}.yaml"
    
    # DINOv2 needs multiples of 28. DINOv3 needs multiples of 32.
    imgsz = 616 if MODEL_TYPE == "dinov2" else 640
    
    # Initialize the model from the custom architecture YAML
    model = YOLO(yaml_config)
    
    print("\nStarting training...")
    # Train the model. 
    # Replace 'coco8.yaml' with your custom dataset YAML path.
    results = model.train(
        data="coco8.yaml",    # Path to dataset configuration
        epochs=100,           # Number of epochs
        imgsz=imgsz,          # Image size (616 for DINOv2, 640 for DINOv3)
        batch=16,             # Batch size
        device=0,             # GPU id (use '' for CPU)
        project=f"{MODEL_TYPE.upper()}_Runs", # Save directory for results
        name="train_experiment",
        freeze=["0.backbone"],# Freeze ONLY the DINO backbone (keeps projection layers trainable)
        amp=True,             # Re-enabled AMP (FP32 Gram matrix fix prevents overflow)
        lr0=0.001             # Lower learning rate (0.01 default is too high for these features)
    )
    print("\nTraining Complete!")

if __name__ == "__main__":
    main()
