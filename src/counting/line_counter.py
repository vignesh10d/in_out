import numpy as np

class LineCounter:
    """
    Evaluates if a centroid has crossed a virtual line using vector math.
    Incorporates hysteresis to prevent double counting from centroid jitter.
    """
    def __init__(self, p1: tuple, p2: tuple, hysteresis_px: float = 15.0):
        self.p1 = np.array(p1, dtype=np.float32)
        self.p2 = np.array(p2, dtype=np.float32)
        self.hysteresis = hysteresis_px
        
        # Calculate line vector and normal vector
        line_vec = self.p2 - self.p1
        # Normal vector perpendicular to the line (-dy, dx)
        normal_vec = np.array([-line_vec[1], line_vec[0]])
        
        # Normalize the normal vector
        norm = np.linalg.norm(normal_vec)
        if norm == 0:
            raise ValueError("Line points p1 and p2 cannot be identical")
        self.normal = normal_vec / norm

    def get_side(self, centroid: tuple) -> str:
        """
        Determines which side of the line the centroid is on.
        Returns:
            "A" if distance > +hysteresis
            "B" if distance < -hysteresis
            "ZONE" if within the dead-band
        """
        c = np.array(centroid, dtype=np.float32)
        # Dot product of (centroid - P1) with normal vector gives signed distance
        dist = np.dot(c - self.p1, self.normal)

        if dist > self.hysteresis:
            return "A"
        elif dist < -self.hysteresis:
            return "B"
        else:
            return "ZONE"

    def check_crossing(self, prev_side: str, curr_side: str) -> str:
        """
        Checks if a valid crossing occurred between frames.
        Returns:
            "IN" if moving from B -> A
            "OUT" if moving from A -> B
            None if no valid crossing
        """
        if prev_side is None or curr_side is None:
            return None
        if prev_side == "ZONE" or curr_side == "ZONE":
            return None
            
        if prev_side == "B" and curr_side == "A":
            return "IN"
        elif prev_side == "A" and curr_side == "B":
            return "OUT"
            
        return None
