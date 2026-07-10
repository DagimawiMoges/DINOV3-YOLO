import cv2
import json
import torch
import numpy as np
import argparse
import gc
import os
from ultralytics import YOLO

def main():
    # Hardcoded configuration for Google Colab
    WEIGHTS_PATH = "/content/drive/MyDrive/AI_in_aviation_copied_dataset/DINOV2_Runs/train_experiment-3/weights/best.engine"
    SOURCE_VIDEO = "/content/your_video_path.mp4"  # <-- REPLACE THIS with your video path in Colab
    CHUNK_MINUTES = 1.0

    # Pre-load DINOv2 into sys.modules to prevent unpickling errors
    try:
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False)
    except Exception:
        pass

    print(f"Loading YOLO model from {WEIGHTS_PATH}...")
    model = YOLO(WEIGHTS_PATH)
    
    cap = cv2.VideoCapture(SOURCE_VIDEO)
    if not cap.isOpened():
        print(f"Error: Could not open video {SOURCE_VIDEO}")
        return
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 30.0 # fallback
        
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Calculate exactly how many frames make up the requested chunk length
    frames_per_chunk = int(fps * 60 * CHUNK_MINUTES)
    
    chunk_idx = 1
    frame_idx_in_chunk = 0
    global_frame_idx = 0
    
    out = None
    results_json = []
    
    print(f"Video loaded: {frame_width}x{frame_height} at {fps} FPS.")
    print(f"Processing in chunks of {frames_per_chunk} frames ({CHUNK_MINUTES} minutes)...")

    while True:
        ret, frame = cap.read()
        
        # If we reached the end of a chunk OR the video is completely over
        if not ret or frame_idx_in_chunk >= frames_per_chunk:
            if out is not None:
                out.release()
                out = None
                
            if len(results_json) > 0:
                json_name = f"results_chunk_{chunk_idx}.json"
                with open(json_name, "w") as f:
                    json.dump(results_json, f, indent=4)
                print(f"✅ Chunk {chunk_idx} finished! Saved video and {json_name}.")
                
            # 🧹 AGGRESSIVELY FREE RAM
            results_json = []
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            if not ret:
                print("Inference completed on entire video!")
                break # Video is completely finished
                
            chunk_idx += 1
            frame_idx_in_chunk = 0
            print(f"⏳ Starting Chunk {chunk_idx}...")
            
        if out is None:
            # Initialize a new VideoWriter for the current chunk
            vid_name = f"output_chunk_{chunk_idx}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(vid_name, fourcc, fps, (frame_width, frame_height))
            
        global_frame_idx += 1
        frame_idx_in_chunk += 1
        
        # Run inference (silent mode to keep terminal clean)
        preds = model.track(frame, persist=True, tracker="botsort.yaml", show=False, verbose=False)
        
        # Draw bounding boxes and write to the chunk video
        annotated_frame = preds[0].plot()
        out.write(annotated_frame)
        
        # Save JSON data
        detected_objects = []
        boxes = preds[0].boxes
        if boxes is not None and boxes.id is not None:
            for box, track_id, cls in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy(), boxes.cls.cpu().numpy()):
                x1, y1, x2, y2 = map(int, box)
                detected_objects.append({
                    "track_id": int(track_id),
                    "class": int(cls),
                    "bbox": [x1, y1, x2, y2]
                })
                
        results_json.append({
            "global_frame": global_frame_idx,
            "chunk_frame": frame_idx_in_chunk,
            "detected_objects": detected_objects
        })

    cap.release()

if __name__ == "__main__":
    main()
