import cv2
import logging
import time
import os
from src.stream.rtsp_reader import RTSPReader
from src.detection.detector import PersonDetector
from src.tracking.tracker import TrackerWrapper
from src.tracking.track_state import TrackStateManager
from src.counting.line_counter import LineCounter

logger = logging.getLogger(__name__)

class Pipeline:
    def __init__(self, camera_config: dict, line_config: dict):
        self.camera_id = camera_config['id']
        self.name = camera_config['name']
        self.rtsp_url = camera_config['rtsp_url']
        
        # Initialize components
        self.stream = RTSPReader(self.rtsp_url)
        self.detector = PersonDetector(conf_thresh=camera_config.get('detector_conf', 0.45))
        self.tracker_wrap = TrackerWrapper(tracker_type=camera_config.get('tracker', 'botsort.yaml'))
        self.state_mgr = TrackStateManager()
        
        # Line counter
        p1 = line_config['p1']
        p2 = line_config['p2']
        hysteresis = line_config.get('hysteresis_px', 15)
        self.line_counter = LineCounter(p1, p2, hysteresis_px=hysteresis)
        
        # Counters
        self.total_in = 0
        self.total_out = 0

    def run(self):
        logger.info(f"Starting pipeline for {self.camera_id}. Recording for 5 minutes...")
        self.stream.start()
        
        # We need the first frame to get the dimensions for the video writer
        frame = None
        while frame is None:
            frame = self.stream.get_frame()
            time.sleep(0.1)
            
        height, width = frame.shape[:2]
        
        # Ensure output directory exists
        os.makedirs("output", exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        output_file = f"output/recording_{self.camera_id}_{timestamp}.mp4"
        
        # Initialize VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 20.0 # Approximate RTSP FPS
        out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
        
        logger.info(f"Writing to {output_file}...")
        
        start_time = time.time()
        
        try:
            while True:
                # Break after 5 minutes (300 seconds)
                if time.time() - start_time > 700:
                    logger.info("5 minutes reached. Stopping recording.")
                    break
                    
                frame = self.stream.get_frame()
                if frame is None:
                    time.sleep(0.01)
                    continue
                    
                display = frame.copy()
                
                # Draw the line
                cv2.line(display, tuple(int(x) for x in self.line_counter.p1), 
                         tuple(int(x) for x in self.line_counter.p2), (0, 255, 0), 3)

                # Run tracking (returns Results object)
                results = self.tracker_wrap.track(self.detector.model, frame)
                
                active_ids = []
                
                if results.boxes is not None and results.boxes.id is not None:
                    boxes = results.boxes.xyxy.cpu().numpy()
                    track_ids = results.boxes.id.cpu().numpy().astype(int)
                    
                    for box, t_id in zip(boxes, track_ids):
                        active_ids.append(t_id)
                        x1, y1, x2, y2 = box
                        # Use bottom-center (feet) for more accurate floor-line crossing
                        centroid = ((x1 + x2) / 2, y2)
                        
                        # Determine current side
                        curr_side = self.line_counter.get_side(centroid)
                        prev_side = self.state_mgr.get_state(t_id)
                        
                        # Check crossing
                        crossing = self.line_counter.check_crossing(prev_side, curr_side)
                        if crossing == "IN":
                            self.total_in += 1
                            logger.info(f"Track {t_id} crossed IN. Total: {self.total_in}")
                        elif crossing == "OUT":
                            self.total_out += 1
                            logger.info(f"Track {t_id} crossed OUT. Total: {self.total_out}")
                            
                        # KEY FIX: Only update state when on a definitive side (A or B).
                        # Never store ZONE — this preserves the last confirmed side so that
                        # a full A -> ZONE -> ZONE -> B path is correctly detected as a crossing.
                        if curr_side != "ZONE":
                            self.state_mgr.set_state(t_id, curr_side)
                        
                        # Draw bounding box and track ID
                        color = (0, 255, 255) if curr_side == "A" else (255, 0, 255)
                        if curr_side == "ZONE": color = (0, 165, 255) # Orange in zone
                        
                        cv2.rectangle(display, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        label = f"ID:{t_id} {curr_side}"
                        cv2.putText(display, label, (int(x1), int(y1)-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        # Draw feet point used for crossing detection
                        cv2.circle(display, (int(centroid[0]), int(centroid[1])), 5, color, -1)

                # Cleanup old tracks
                self.state_mgr.cleanup_old_tracks(active_ids)
                
                # Draw stats overlay
                occupancy = max(0, self.total_in - self.total_out)
                text = f"IN: {self.total_in} | OUT: {self.total_out} | OCCUPANCY: {occupancy}"
                
                # Create a black background rectangle for text readability
                cv2.rectangle(display, (10, 10), (600, 60), (0, 0, 0), -1)
                cv2.putText(display, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

                # Show frame
                # cv2.imshow(self.name, display)
                
                # Write to video file
                out.write(display)
                
                # Press 'q' to quit early is removed since we have no window,
                # but you can still press Ctrl+C in terminal
                    
        finally:
            logger.info("Shutting down pipeline and saving video...")
            self.stream.stop()
            out.release()
            cv2.destroyAllWindows()
