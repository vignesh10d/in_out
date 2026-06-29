import os
import json
import time
from collections import defaultdict
import cv2

# Gender prediction confidence guard: if |prob - 0.5| < this, report "Unknown"
GENDER_CONF_THRESH = 0.15

def get_age_group(age: float) -> str:
    if age < 13:
        return "Child"
    elif 13 <= age < 20:
        return "Teenage"
    elif 20 <= age < 60:
        return "Adult"
    else:
        return "Senior Citizen"

class DemographicsHistory:
    def __init__(self, inactivity_threshold=30, alpha=0.15, min_obs=3):
        self.inactivity_threshold = inactivity_threshold
        self.alpha   = alpha    # EMA smoothing factor (0=slow/stable, 1=instant)
        self.min_obs = min_obs  # Min frames before a track is written to JSONL

        # EMA state per track
        self.ema_age         = {}  # track_id -> float
        self.ema_gender_prob = {}  # track_id -> float (male probability)
        self.ema_conf        = {}  # track_id -> float (detection confidence)

        # Metadata for JSONL output
        self.first_seen      = {}  # track_id -> timestamp string
        self.last_seen_frame = {}  # track_id -> frame_index
        self.frame_count     = defaultdict(int)

        # Best crop: track_id -> { "crop": image, "area": int }
        self.best_crops = {}

        # Session-level cumulative counters for HUD overlay
        self.finalized_summary = {
            "total": 0,
            "gender":    {"Male": 0, "Female": 0, "Unknown": 0},
            "age_group": {"Child": 0, "Teenage": 0, "Adult": 0, "Senior Citizen": 0},
        }
        
    def update(self, track_id, age, gender_prob, conf, frame_idx, person_crop, bbox, current_timestamp):
        """Update EMA state for a track. conf = |male_prob - 0.5| * 2  (0=uncertain, 1=certain)."""
        if track_id not in self.ema_age:
            # First observation: initialise EMA directly
            self.ema_age[track_id]         = age
            self.ema_gender_prob[track_id] = gender_prob
            self.ema_conf[track_id]        = conf
        else:
            # Confidence-weighted alpha: high-quality frames adapt the EMA faster
            eff_alpha = self.alpha + (1.0 - self.alpha) * conf
            self.ema_age[track_id]         = eff_alpha * age         + (1.0 - eff_alpha) * self.ema_age[track_id]
            self.ema_gender_prob[track_id] = eff_alpha * gender_prob + (1.0 - eff_alpha) * self.ema_gender_prob[track_id]
            self.ema_conf[track_id]        = eff_alpha * conf        + (1.0 - eff_alpha) * self.ema_conf[track_id]

        if track_id not in self.first_seen:
            self.first_seen[track_id] = current_timestamp
        self.last_seen_frame[track_id] = frame_idx
        self.frame_count[track_id] += 1

        # Keep the crop with the largest bounding-box area
        x1, y1, x2, y2 = bbox
        area = (x2 - x1) * (y2 - y1)
        if person_crop is not None and person_crop.size > 0:
            if track_id not in self.best_crops or area > self.best_crops[track_id]["area"]:
                self.best_crops[track_id] = {"crop": person_crop.copy(), "area": area}

    def get_aggregated(self, track_id):
        """Return EMA-smoothed age and gender for live overlay annotation."""
        if track_id not in self.ema_age:
            return None, None
            
        ema_age  = self.ema_age[track_id]
        ema_prob = self.ema_gender_prob[track_id]

        # Gender confidence guard: refuse to label when too close to decision boundary
        if abs(ema_prob - 0.5) < GENDER_CONF_THRESH:
            agg_gender = "Unknown"
        else:
            agg_gender = "Male" if ema_prob >= 0.5 else "Female"

        return round(float(ema_age), 1), agg_gender
        
    def finalize_track(self, track_id, jsonl_file, crops_dir):
        """Finalize a track: write JSONL record, save best crop, update session summary."""
        if track_id not in self.first_seen:
            return

        # Minimum observation guard: discard noise/ghost tracks
        if self.frame_count[track_id] < self.min_obs:
            self.clear_track(track_id)
            return

        agg_age, agg_gender = self.get_aggregated(track_id)
        if agg_age is None or agg_gender is None:
            # Not enough data or EMA failed to initialize
            self.clear_track(track_id)
            return
            
        age_group = get_age_group(agg_age)

        # High-precision timestamp in filename prevents collision on track-ID reuse
        crop_path = ""
        if track_id in self.best_crops:
            os.makedirs(crops_dir, exist_ok=True)
            ts_str = self.first_seen[track_id].replace(":", "").replace("-", "").replace("T", "_")
            crop_path = os.path.join(crops_dir, f"track_{track_id}_{ts_str}.jpg")
            cv2.imwrite(crop_path, self.best_crops[track_id]["crop"])

        record = {
            "track_id":   int(track_id),
            "gender":     agg_gender,
            "age":        agg_age,
            "age_group":  age_group,
            "image_path": crop_path,
            "first_seen": self.first_seen[track_id],
            "frame_count": self.frame_count[track_id],
            "ema_conf":   round(float(self.ema_conf.get(track_id, 0.0)), 4),
        }

        # Ensure directory for jsonl file exists
        jsonl_dir = os.path.dirname(jsonl_file)
        if jsonl_dir:
            os.makedirs(jsonl_dir, exist_ok=True)

        with open(jsonl_file, "a") as f:
            f.write(json.dumps(record) + "\n")

        # Update session-level cumulative counters for HUD
        self.finalized_summary["total"] += 1
        self.finalized_summary["gender"][agg_gender] = \
            self.finalized_summary["gender"].get(agg_gender, 0) + 1
        self.finalized_summary["age_group"][age_group] = \
            self.finalized_summary["age_group"].get(age_group, 0) + 1

        self.clear_track(track_id)
        
    def clear_track(self, track_id):
        for store in [self.ema_age, self.ema_gender_prob, self.ema_conf,
                      self.first_seen, self.last_seen_frame, self.best_crops]:
            store.pop(track_id, None)
        self.frame_count.pop(track_id, None)

    def check_expired_tracks(self, current_frame_idx, jsonl_file, crops_dir):
        """Finalize any track inactive for more than inactivity_threshold frames."""
        expired_ids = [
            tid for tid, last_frame in list(self.last_seen_frame.items())
            if current_frame_idx - last_frame > self.inactivity_threshold
        ]
        for track_id in expired_ids:
            self.finalize_track(track_id, jsonl_file, crops_dir)
