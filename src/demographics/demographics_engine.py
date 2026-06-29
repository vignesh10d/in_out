import os
import sys
import torch
from ultralytics import YOLO

# Dynamically add the current directory to sys.path so 'mivolo' package can be imported as a top-level package
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from mivolo.model.create_timm_model import create_model
from src.demographics.face_matcher import (
    assign_faces_to_persons,
    crop_and_mask_object,
    prepare_crop
)

class DemographicsEngine:
    """
    Wraps the secondary YOLO face+person tracker and the MiVOLO model
    for age and gender estimation.
    """
    def __init__(self, mivolo_ckpt: str, yolo_weights: str, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Initializing DemographicsEngine on device: {self.device}")
        
        # 1. Load YOLOv8 face+person detector
        print(f"[INFO] Loading YOLO detector from: {yolo_weights}")
        self.yolo_model = YOLO(yolo_weights)
        self.yolo_model.fuse()
        
        # 2. Load MiVOLO Timm model
        print(f"[INFO] Loading MiVOLO timm model from: {mivolo_ckpt}")
        state = torch.load(mivolo_ckpt, map_location="cpu")
        self.min_age = state["min_age"]
        self.max_age = state["max_age"]
        self.avg_age = state["avg_age"]
        self.input_size = state["state_dict"]["pos_embed"].shape[1] * 16  # Typically 224
        
        model_name = f"mivolo_d1_{self.input_size}"
        self.mivolo_model = create_model(
            model_name=model_name,
            num_classes=3,
            in_chans=6,  # Combined Face + Body input
            pretrained=False,
            checkpoint_path=mivolo_ckpt,
            filter_keys=["fds."],
        )
        
        self.mivolo_model = self.mivolo_model.to(self.device).eval()
        self.use_half = False
        if "cuda" in self.device:
            self.use_half = True
            self.mivolo_model = self.mivolo_model.half()
            
        # Warmup phase
        print("[INFO] Warming up MiVOLO model...")
        warmup_input = torch.randn((1, 6, self.input_size, self.input_size), device=self.device)
        if self.use_half:
            warmup_input = warmup_input.half()
        for _ in range(5):
            with torch.no_grad():
                _ = self.mivolo_model(warmup_input)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        print("[INFO] DemographicsEngine initialization complete.")

    def run_yolo(self, frame) -> tuple[list, list]:
        """
        Runs YOLO tracking on a frame to detect persons and faces.
        Returns:
            persons: list of {"id": track_id, "box": bbox, "cat": "person"}
            faces: list of {"id": track_id, "box": bbox, "cat": "face"}
        """
        results = self.yolo_model.track(frame, persist=True, verbose=False, tracker="botsort.yaml")
        persons = []
        faces = []
        
        if len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                for i in range(len(boxes)):
                    box = boxes.xyxy[i].cpu().numpy()
                    cls = int(boxes.cls[i].item())
                    class_name = self.yolo_model.names[cls]
                    track_id = int(boxes.id[i].item())
                    
                    obj_info = {"id": track_id, "box": box, "cat": class_name}
                    
                    if class_name == "person":
                        persons.append(obj_info)
                    elif class_name == "face":
                        faces.append(obj_info)
                        
        return persons, faces

    def infer_batch(self, frame, persons: list, faces: list) -> list:
        """
        Performs face-person matching, prepares crops, and runs MiVOLO inference.
        Returns a list of dicts:
            [{"yolo_id": pid, "box": p_box, "crop": person_crop, "age": age,
              "male_prob": male_prob, "gender_conf": gender_conf}, ...]
        """
        if not persons:
            return []
            
        # Match faces to persons
        person_faces = assign_faces_to_persons(persons, faces)
        all_objects = persons + faces
        
        batch_inputs = []
        valid_persons = []
        
        for p in persons:
            pid = p["id"]
            p_box = p["box"]
            f_box = person_faces.get(pid, None)
            
            # Extract crops using overlap masking/blackout
            person_crop = crop_and_mask_object(frame, p_box, "person", all_objects, ["face", "person"])
            if person_crop is None:
                continue
                
            face_crop = None
            if f_box is not None:
                face_crop = crop_and_mask_object(frame, f_box, "face", all_objects, [])
                
            # Preprocess and normalize
            person_tensor = prepare_crop(person_crop, target_size=self.input_size, device=self.device)
            face_tensor = prepare_crop(face_crop, target_size=self.input_size, device=self.device)
            
            # Concatenate into 6-channel tensor
            combined_tensor = torch.cat((face_tensor, person_tensor), dim=1)
            if self.use_half:
                combined_tensor = combined_tensor.half()
                
            batch_inputs.append(combined_tensor)
            valid_persons.append({
                "id": pid,
                "box": p_box,
                "crop": person_crop
            })
            
        if not batch_inputs:
            return []
            
        batch_tensor = torch.cat(batch_inputs, dim=0)
        
        with torch.no_grad():
            preds = self.mivolo_model(batch_tensor)
            
        # Parse predictions
        gender_probs = preds[:, :2].softmax(dim=-1)
        age_raw = preds[:, 2]
        
        results = []
        for i, p in enumerate(valid_persons):
            male_prob = gender_probs[i][0].item()
            age = age_raw[i].item() * (self.max_age - self.min_age) + self.avg_age
            gender_conf = abs(male_prob - 0.5) * 2
            
            results.append({
                "yolo_id": p["id"],
                "box": p["box"],
                "crop": p["crop"],
                "age": age,
                "male_prob": male_prob,
                "gender_conf": gender_conf
            })
            
        return results
