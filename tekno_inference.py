import cv2
import json
import torch
import numpy as np
import argparse
from ultralytics import YOLO

# Pre-load DINOv2 into the environment so YOLO can successfully unpickle the backbone
try:
    torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False)
except Exception:
    pass

def estimate_position(frame):
    """
    Placeholder for Task 2: Position Estimation (Teammate's method)
    Returns: x, y, z translation
    """
    return 0.0, 0.0, 0.0

def calculate_homography(prev_frame, curr_frame):
    """
    Calculates the homography matrix to align prev_frame to curr_frame
    to compensate for camera motion (ego-motion).
    """
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    
    # Extract good features to track
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30)
    
    if prev_pts is None or len(prev_pts) < 4:
        return np.eye(3) # Not enough points, assume no camera motion
        
    # Calculate optical flow
    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    
    # Filter good points
    good_prev = prev_pts[status == 1]
    good_curr = curr_pts[status == 1]
    
    if len(good_prev) < 4:
        return np.eye(3)
        
    # Find homography
    H, _ = cv2.findHomography(good_prev, good_curr, cv2.RANSAC, 3.0)
    if H is None:
        return np.eye(3)
        
    return H

def check_landing_status(landing_box, obstacle_boxes, frame_width, frame_height):
    """
    Checks if a landing area (UAP or UAI) is suitable for landing.
    landing_status = 0 (Not Suitable) if there are obstacles inside it or if it's partially out of frame.
    landing_status = 1 (Suitable) otherwise.
    """
    lx1, ly1, lx2, ly2 = landing_box
    
    # Check if partially out of frame
    if lx1 <= 0 or ly1 <= 0 or lx2 >= frame_width or ly2 >= frame_height:
        return 0
        
    # Check intersection with obstacles (vehicles, humans)
    for ox1, oy1, ox2, oy2 in obstacle_boxes:
        # Check for overlap (IoU > 0 or simple intersection)
        if not (ox2 < lx1 or ox1 > lx2 or oy2 < ly1 or oy1 > ly2):
            return 0 # Overlap found, not suitable
            
    return 1

def main():
    parser = argparse.ArgumentParser(description="TEKNOFEST 2026 Inference Script")
    parser.add_argument("--weights", type=str, default="/home/dagi/Downloads/best.pt", help="Path to trained model weights")
    parser.add_argument("--source", type=str, required=True, help="Path to the video to predict on")
    args = parser.parse_args()

    model = YOLO(args.weights)
    
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print("Error opening video stream or file")
        return
        
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    prev_frame = None
    # Dictionary to store previous centroid of tracked vehicles
    # format: {track_id: (cx, cy)}
    prev_centroids = {}
    
    results_json = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        
        # 1. Run YOLO Tracking (Task 1)
        # Using ByteTrack or BoT-SORT built into ultralytics for motion tracking
        preds = model.track(frame, persist=True, tracker="botsort.yaml", show=False, verbose=True)
        
        # Manually display the frame to prevent OpenCV threading/blinking bugs
        annotated_frame = preds[0].plot()
        cv2.imshow("TEKNOFEST Inference Live", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # 2. Ego-Motion Compensation
        H = np.eye(3)
        if prev_frame is not None:
            H = calculate_homography(prev_frame, frame)
            
        # 3. Position Estimation (Task 2)
        tx, ty, tz = estimate_position(frame)
        
        detected_objects = []
        obstacle_boxes = []
        landing_candidates = []
        
        boxes = preds[0].boxes
        if boxes is not None and boxes.id is not None:
            for box, track_id, cls in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy(), boxes.cls.cpu().numpy()):
                x1, y1, x2, y2 = map(int, box)
                cls_id = int(cls)
                
                # --- Spec Class Mapping ---
                # Your trained model: 0:Taşıt, 1:İnsan, 2:UAİ, 3:UAP
                # Spec requires: 0:Taşıt, 1:İnsan, 2:UAP, 3:UAİ
                spec_cls_id = cls_id
                if cls_id == 2:
                    spec_cls_id = 3 # UAİ
                elif cls_id == 3:
                    spec_cls_id = 2 # UAP
                    
                obj_data = {
                    "cls": str(spec_cls_id),
                    "landing_status": "-1",
                    "motion_status": "-1",
                    "top_left_x": x1,
                    "top_left_y": y1,
                    "bottom_right_x": x2,
                    "bottom_right_y": y2
                }
                
                if spec_cls_id in [0, 1]:
                    # Vehicle or Human -> Obstacles for landing areas
                    obstacle_boxes.append((x1, y1, x2, y2))
                
                if spec_cls_id == 0:
                    # Vehicle -> Check motion status
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    motion_status = 0 # Default stationary
                    
                    if track_id in prev_centroids:
                        prev_cx, prev_cy = prev_centroids[track_id]
                        
                        # Warp previous centroid with homography to expected current position
                        prev_pt = np.array([[[prev_cx, prev_cy]]], dtype=np.float32)
                        expected_pt = cv2.perspectiveTransform(prev_pt, H)
                        expected_cx, expected_cy = expected_pt[0][0]
                        
                        # Calculate distance between expected and actual position
                        dist = np.sqrt((cx - expected_cx)**2 + (cy - expected_cy)**2)
                        
                        # Threshold for real-world motion (can be tuned)
                        if dist > 5.0:
                            motion_status = 1
                            
                    prev_centroids[track_id] = (cx, cy)
                    obj_data["motion_status"] = str(motion_status)
                    
                elif spec_cls_id in [2, 3]:
                    # UAP or UAI -> Needs landing status check
                    landing_candidates.append(obj_data)
                    
                detected_objects.append(obj_data)
        
        # 4. Check Landing Status for UAP/UAI
        for obj in landing_candidates:
            box = (obj["top_left_x"], obj["top_left_y"], obj["bottom_right_x"], obj["bottom_right_y"])
            obj["landing_status"] = str(check_landing_status(box, obstacle_boxes, frame_width, frame_height))

        # 5. Format output JSON for this frame
        frame_data = {
            "id": f"pred_{frame_idx}",
            "user": "http://example.com/team_info",
            "frame": f"frame_{frame_idx}",
            "detected_objects": detected_objects,
            "detected_translations": [
                {
                    "translation_x": tx,
                    "translation_y": ty,
                    "translation_z": tz
                }
            ],
            "detected_undefined_objects": [] # Task 3 output placeholder
        }
        
        results_json.append(frame_data)
        prev_frame = frame.copy()

    cap.release()
    cv2.destroyAllWindows()
    
    # Save the output to a JSON file
    with open("results.json", "w") as f:
        json.dump(results_json, f, indent=4)
        
    print(f"Processed {frame_idx} frames. Results saved to results.json")

if __name__ == "__main__":
    main()
