import logging

logger = logging.getLogger(__name__)

class TrackerWrapper:
    """
    Wraps the tracking functionality. We pass the detection model to the tracker
    to handle the persistence of IDs across frames.
    Note: Ultralytics models have built-in tracking via `model.track()`
    We will use that directly in the pipeline, but this class can encapsulate
    any custom tracker configurations if needed.
    """
    def __init__(self, tracker_type: str = "botsort.yaml"):
        self.tracker_type = tracker_type
        logger.info(f"Using tracker: {self.tracker_type}")

    def track(self, model, frame, persist=True):
        """
        Runs tracking on a frame.
        """
        dev = getattr(model, 'device', 'cpu')
        results = model.track(
            frame, 
            persist=persist, 
            tracker=self.tracker_type, 
            classes=[0], 
            verbose=False,
            device=dev
        )
        return results[0]
