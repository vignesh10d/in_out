import cv2
import json
import os
import argparse
import sys

def draw_line_editor(camera_id: str, rtsp_url: str):
    print(f"Connecting to {rtsp_url}...")
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print("Failed to open stream.")
        sys.exit(1)
        
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Failed to read a frame.")
        sys.exit(1)
        
    window_name = "Click 2 points to define the line (Press 's' to save, 'c' to clear, 'q' to quit)"
    points = []
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < 2:
                points.append([x, y])
                print(f"Point recorded: {x}, {y}")

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    while True:
        display = frame.copy()
        if len(points) > 0:
            cv2.circle(display, tuple(points[0]), 5, (0, 255, 0), -1)
        if len(points) > 1:
            cv2.circle(display, tuple(points[1]), 5, (0, 255, 0), -1)
            cv2.line(display, tuple(points[0]), tuple(points[1]), (0, 255, 0), 2)
            
        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("Exiting without saving.")
            break
        elif key == ord('c'):
            points.clear()
            print("Cleared points.")
        elif key == ord('s'):
            if len(points) == 2:
                lines_file = "config/lines.json"
                os.makedirs("config", exist_ok=True)
                
                data = {}
                if os.path.exists(lines_file):
                    with open(lines_file, "r") as f:
                        data = json.load(f)
                        
                data[camera_id] = {
                    "p1": points[0],
                    "p2": points[1],
                    "hysteresis_px": 15
                }
                
                with open(lines_file, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Saved line configuration to {lines_file}")
                break
            else:
                print("You must define exactly 2 points before saving.")
                
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=str, required=True, help="Camera ID")
    parser.add_argument("--url", type=str, required=True, help="RTSP URL")
    args = parser.parse_args()
    draw_line_editor(args.camera, args.url)
