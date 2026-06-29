from ultralytics import RTDETR
import logging
import torch

logger = logging.getLogger(__name__)

class PersonDetector:
    """
    Wrapper for Ultralytics RT-DETR focused strictly on person detection.
    """
    def __init__(self, model_name: str = "rtdetr-l.pt", conf_thresh: float = 0.45, device: str = None):
        self.conf_thresh = conf_thresh
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Loading RT-DETR model: {model_name} on {self.device}")
        self.model = RTDETR(model_name)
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
            device=self.device
        )
        return results[0]
