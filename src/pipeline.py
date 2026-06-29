import cv2
import logging
import time
import os
from src.stream.rtsp_reader import RTSPReader
from src.detection.detector import PersonDetector
from src.tracking.tracker import TrackerWrapper
from src.tracking.track_state import TrackStateManager
from src.counting.line_counter import LineCounter

# Demographics imports
from src.demographics.demographics_engine import DemographicsEngine
from src.demographics.demographics_history import DemographicsHistory, get_age_group
from src.demographics.face_matcher import match_yolo_to_rtdetr
from src.demographics.hud import draw_hud

logger = logging.getLogger(__name__)

class Pipeline:
    def __init__(self, camera_config: dict, line_config: dict):
        self.camera_id = camera_config['id']
        self.name = camera_config['name']
        self.rtsp_url = camera_config['rtsp_url']
        
        # Initialize components
        self.stream = RTSPReader(self.rtsp_url)
        self.duration = camera_config.get('duration', 300) # Recording duration in seconds
        self.detector = PersonDetector(
            model_name=camera_config.get('model', 'rtdetr-l.pt'),
            conf_thresh=camera_config.get('detector_conf', 0.45),
            device=camera_config.get('device', None)
        )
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

        # Demographics Config
        yolo_w = camera_config.get('yolo_weights', 'models/yolov8x_person_face.pt')
        mivolo_c = camera_config.get('mivolo_ckpt', 'models/mivolo_imdb.pth.tar')
        self.demo_engine = DemographicsEngine(
            mivolo_ckpt=mivolo_c,
            yolo_weights=yolo_w,
            device=camera_config.get('device', None)
        )
        self.demo_history = DemographicsHistory(
            inactivity_threshold=camera_config.get('demo_inactivity_frames', 30),
            min_obs=camera_config.get('demo_min_obs', 3)
        )
        self.demo_interval = camera_config.get('demo_interval_frames', 5)
        self.jsonl_path = camera_config.get('jsonl_output', f'output/{self.camera_id}_demographics.jsonl')
        self.crops_dir = camera_config.get('crops_dir', f'output/{self.camera_id}_crops')

        # Clear/Initialize JSONL file
        if os.path.exists(self.jsonl_path):
            try:
                os.remove(self.jsonl_path)
            except Exception as e:
                logger.warning(f"Failed to remove old JSONL file {self.jsonl_path}: {e}")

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
        frame_idx = 0
        
        try:
            while True:
                # Break after configured duration
                if time.time() - start_time > self.duration:
                    logger.info(f"Configured duration of {self.duration}s reached. Stopping recording.")
                    break
                    
                frame = self.stream.get_frame()
                if frame is None:
                    time.sleep(0.01)
                    continue
                
                frame_idx += 1
                current_timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
                display = frame.copy()
                
                # Draw the line
                cv2.line(display, tuple(int(x) for x in self.line_counter.p1), 
                         tuple(int(x) for x in self.line_counter.p2), (0, 255, 0), 3)

                # Run tracking (returns Results object)
                results = self.tracker_wrap.track(self.detector.model, frame)
                
                active_ids = []
                rtdetr_boxes_dict = {}
                
                if results.boxes is not None and results.boxes.id is not None:
                    boxes = results.boxes.xyxy.cpu().numpy()
                    track_ids = results.boxes.id.cpu().numpy().astype(int)
                    
                    for box, t_id in zip(boxes, track_ids):
                        t_id = int(t_id)
                        active_ids.append(t_id)
                        rtdetr_boxes_dict[t_id] = box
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
                        
                        # Fetch demographics if available
                        agg_age, agg_gender = self.demo_history.get_aggregated(t_id)
                        
                        # Draw bounding box and track ID
                        color = (0, 255, 255) if curr_side == "A" else (255, 0, 255)
                        if curr_side == "ZONE": color = (0, 165, 255) # Orange in zone
                        
                        cv2.rectangle(display, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        
                        label = f"ID:{t_id} {curr_side}"
                        if agg_age is not None and agg_gender is not None:
                            age_grp = get_age_group(agg_age)
                            label += f" | {agg_gender} | {age_grp}"
                            
                        cv2.putText(display, label, (int(x1), int(y1)-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        # Draw feet point used for crossing detection
                        cv2.circle(display, (int(centroid[0]), int(centroid[1])), 5, color, -1)

                # Run Demographics every N frames
                if frame_idx % self.demo_interval == 0:
                    persons_yolo, faces_yolo = self.demo_engine.run_yolo(frame)
                    logger.info(f"Frame {frame_idx}: YOLO detected {len(persons_yolo)} persons, {len(faces_yolo)} faces. RT-DETR has {len(rtdetr_boxes_dict)} active tracks.")
                    # Bridge YOLO person tracks to RT-DETR track IDs
                    id_map = match_yolo_to_rtdetr(persons_yolo, rtdetr_boxes_dict)
                    if id_map:
                        logger.info(f"Bridge ID Map: {id_map}")
                    # Run demographics inference
                    demo_results = self.demo_engine.infer_batch(frame, persons_yolo, faces_yolo)
                    if demo_results:
                        logger.info(f"MiVOLO inferred demographics for {len(demo_results)} persons.")
                    for res in demo_results:
                        y_id = res["yolo_id"]
                        r_id = id_map.get(y_id)
                        if r_id is not None:
                            logger.info(f"Updating demographics for RT-DETR ID {r_id} (YOLO ID {y_id}): Age {res['age']:.1f}, Male Prob {res['male_prob']:.2f}")
                            self.demo_history.update(
                                r_id,
                                res["age"],
                                res["male_prob"],
                                res["gender_conf"],
                                frame_idx,
                                res["crop"],
                                res["box"],
                                current_timestamp
                            )

                # Check and finalize inactive tracks in this frame
                self.demo_history.check_expired_tracks(frame_idx, self.jsonl_path, self.crops_dir)

                # Cleanup old tracks
                self.state_mgr.cleanup_old_tracks(active_ids)
                
                # Draw stats overlay
                occupancy = max(0, self.total_in - self.total_out)
                text = f"IN: {self.total_in} | OUT: {self.total_out} | OCCUPANCY: {occupancy}"
                
                # Create a black background rectangle for text readability
                cv2.rectangle(display, (10, 10), (600, 60), (0, 0, 0), -1)
                cv2.putText(display, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

                # Draw session summary HUD overlay
                draw_hud(display, self.demo_history.finalized_summary)
                
                # Show frame
                # cv2.imshow(self.name, display)
                
                # Write to video file
                out.write(display)
                
                # Press 'q' to quit early is removed since we have no window,
                # but you can still press Ctrl+C in terminal
                    
        finally:
            logger.info("Shutting down pipeline and saving video...")
            # Finalize all remaining active tracks on exit
            active_track_ids = list(self.demo_history.first_seen.keys())
            logger.info(f"Finalizing {len(active_track_ids)} active tracks...")
            for track_id in active_track_ids:
                self.demo_history.finalize_track(track_id, self.jsonl_path, self.crops_dir)
                
            self.stream.stop()
            out.release()
            cv2.destroyAllWindows()
