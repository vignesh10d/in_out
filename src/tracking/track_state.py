class TrackStateManager:
    """
    Maintains the state of each tracked object relative to the counting line.
    Prevents jitter double-counting by storing where the centroid was last seen.
    """
    def __init__(self):
        # track_id -> "A" | "B" | "ZONE"
        self.states = {}

    def get_state(self, track_id: int) -> str:
        return self.states.get(track_id, None)

    def set_state(self, track_id: int, state: str):
        self.states[track_id] = state

    def remove_state(self, track_id: int):
        if track_id in self.states:
            del self.states[track_id]
            
    def cleanup_old_tracks(self, active_track_ids: list):
        """
        Removes states for tracks that are no longer active to prevent memory leaks
        """
        lost_tracks = set(self.states.keys()) - set(active_track_ids)
        for t_id in lost_tracks:
            self.remove_state(t_id)
