from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)

class PersonDetector:
    """
    Wrapper for Ultralytics YOLOv8 focused strictly on person detection.
    """
    def __init__(self, model_name: str = "yolov8n.pt", conf_thresh: float = 0.45):
        self.conf_thresh = conf_thresh
        logger.info(f"Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        # class 0 in COCO is person
        self.classes = [0]
        
    def detect(self, frame):
        """
        Runs inference on a single BGR frame.
        Returns: Results object containing detections
        """
        # Run inference
        results = self.model(
            frame, 
            classes=self.classes, 
            conf=self.conf_thresh,
            verbose=False,
            device='cpu' # Using CPU by default, easily swappable if CUDA is present
        )
        return results[0]
