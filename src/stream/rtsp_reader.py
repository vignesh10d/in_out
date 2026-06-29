import cv2
import time
import threading
from queue import Queue, Empty
import logging

logger = logging.getLogger(__name__)

class RTSPReader:
    """
    A robust background thread for reading RTSP streams using OpenCV.
    Ensures that the consumer always gets the absolute latest frame by dropping
    stale frames from the queue, preventing buffering delays.
    Includes auto-reconnect logic with exponential backoff.
    """
    def __init__(self, rtsp_url: str, reconnect_delay: int = 1):
        self.rtsp_url = rtsp_url
        self.reconnect_delay = reconnect_delay
        self.q = Queue(maxsize=1)
        self.stopped = False
        self.cap = None
        self.t = threading.Thread(target=self._update, daemon=True)

    def start(self):
        self.t.start()
        return self

    def _update(self):
        backoff = self.reconnect_delay
        
        while not self.stopped:
            try:
                if self.cap is None or not self.cap.isOpened():
                    logger.info(f"Connecting to RTSP stream: {self.rtsp_url}")
                    self.cap = cv2.VideoCapture(self.rtsp_url)
                    
                    if not self.cap.isOpened():
                        logger.warning(f"Failed to open stream. Retrying in {backoff} seconds...")
                        time.sleep(backoff)
                        backoff = min(backoff * 2, 30) # Max 30 sec backoff
                        continue
                    
                    logger.info("Successfully connected to stream.")
                    backoff = self.reconnect_delay # Reset backoff
                    
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Stream disconnected. Attempting to reconnect...")
                    self.cap.release()
                    self.cap = None
                    time.sleep(backoff)
                    continue

                # Ensure queue only has the latest frame
                if not self.q.empty():
                    try:
                        self.q.get_nowait()
                    except Empty:
                        pass
                
                self.q.put(frame)
                
            except Exception as e:
                logger.error(f"Error in RTSP reader thread: {e}")
                if self.cap:
                    self.cap.release()
                    self.cap = None
                time.sleep(backoff)

    def get_frame(self):
        try:
            return self.q.get_nowait()
        except Empty:
            return None

    def stop(self):
        self.stopped = True
        self.t.join(timeout=2.0)
        if self.cap:
            self.cap.release()
