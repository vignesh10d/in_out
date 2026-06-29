import numpy as np
import cv2
import torch
from scipy.optimize import linear_sum_assignment

def numpy_box_iou(box1, box2, over_second=False):
    """
    Calculate pairwise intersection-over-union matrix using numpy.
    If over_second is True, returns (intersection / area2 + IoU) / 2.
    """
    if len(box1) == 0 or len(box2) == 0:
        return np.zeros((len(box1), len(box2)))
        
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    
    lt = np.maximum(box1[:, None, :2], box2[:, :2])  # [N, M, 2]
    rb = np.minimum(box1[:, None, 2:], box2[:, 2:])  # [N, M, 2]
    
    wh = np.clip(rb - lt, 0, None)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]
    
    iou = inter / (area1[:, None] + area2 - inter + 1e-8)
    if over_second:
        return (inter / (area2 + 1e-8) + iou) / 2
    return iou

def assign_faces_to_persons(persons, faces, iou_thresh=0.0001):
    """
    Find globally optimal face-to-person association using the Hungarian algorithm.
    """
    if not persons or not faces:
        return {}
        
    person_boxes = np.array([p["box"] for p in persons])
    face_boxes = np.array([f["box"] for f in faces])
    
    cost_matrix = numpy_box_iou(person_boxes, face_boxes, over_second=True)
    person_indices, face_indices = linear_sum_assignment(cost_matrix, maximize=True)
    
    person_faces = {}
    for p_idx, f_idx in zip(person_indices, face_indices):
        iou = cost_matrix[p_idx, f_idx]
        if iou > iou_thresh:
            pid = persons[p_idx]["id"]
            person_faces[pid] = face_boxes[f_idx]
            
    return person_faces

def class_letterbox(im, new_shape=(224, 224), color=(0, 0, 0)):
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im

def prepare_crop(crop, target_size=224, device='cpu'):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    if crop is None or crop.size == 0:
        img = torch.zeros((3, target_size, target_size), dtype=torch.float32)
        mean_t = torch.tensor(mean).view(3, 1, 1)
        std_t = torch.tensor(std).view(3, 1, 1)
        img = (img - mean_t) / std_t
        return img.unsqueeze(0).to(device)
    
    img = class_letterbox(crop, new_shape=(target_size, target_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    img = img / 255.0
    img = (img - mean) / std
    img = img.astype(np.float32).transpose((2, 0, 1))
    
    img_t = torch.from_numpy(img).unsqueeze(0).to(device)
    return img_t

def crop_and_mask_object(full_image, bbox, cur_cat, other_objects, cut_other_classes):
    h, w = full_image.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    obj_image = full_image[y1:y2, x1:x2].copy()
    crop_h, crop_w = obj_image.shape[:2]
    
    if crop_h == 0 or crop_w == 0:
        return obj_image
        
    if cur_cat == "person" and (crop_h < 50 or crop_w < 50):
        return None
        
    if not cut_other_classes:
        return obj_image
        
    CROP_ROUND_RATE = 0.3
    
    for other_obj in other_objects:
        other_box = other_obj["box"]
        other_cat = other_obj["cat"]
        if np.array_equal(bbox, other_box):
            continue
            
        ox1, oy1, ox2, oy2 = other_box.astype(int)
        ix1 = max(x1, ox1)
        iy1 = max(y1, oy1)
        ix2 = min(x2, ox2)
        iy2 = min(y2, oy2)
        
        if ix2 > ix1 and iy2 > iy1:
            rx1 = max(ox1 - x1, 0)
            ry1 = max(oy1 - y1, 0)
            rx2 = min(ox2 - x1, crop_w)
            ry2 = min(oy2 - y1, crop_h)
            
            if other_cat in cut_other_classes:
                if other_cat != "face":
                    if (ry1 / crop_h) < CROP_ROUND_RATE:
                        ry1 = 0
                    if ((crop_h - ry2) / crop_h) < CROP_ROUND_RATE:
                        ry2 = crop_h
                    if (rx1 / crop_w) < CROP_ROUND_RATE:
                        rx1 = 0
                    if ((crop_w - rx2) / crop_w) < CROP_ROUND_RATE:
                        rx2 = crop_w
                obj_image[ry1:ry2, rx1:rx2] = 0
                
    return obj_image

def match_yolo_to_rtdetr(yolo_persons, rtdetr_boxes_dict, iou_thresh=0.3):
    """
    Bridge function: maps YOLO person track IDs to RT-DETR person track IDs
    based on bounding box overlap (IOU).
    yolo_persons: list of dicts with keys "id", "box"
    rtdetr_boxes_dict: dict {rt_detr_track_id: [x1, y1, x2, y2]}
    Returns: dict {yolo_track_id: rt_detr_track_id}
    """
    if not yolo_persons or not rtdetr_boxes_dict:
        return {}

    yolo_ids = [p["id"] for p in yolo_persons]
    yolo_boxes = np.array([p["box"] for p in yolo_persons])
    
    rtdetr_ids = list(rtdetr_boxes_dict.keys())
    rtdetr_boxes = np.array([rtdetr_boxes_dict[rid] for rid in rtdetr_ids])
    
    cost_matrix = numpy_box_iou(yolo_boxes, rtdetr_boxes)
    yolo_indices, rtdetr_indices = linear_sum_assignment(cost_matrix, maximize=True)
    
    mapping = {}
    for y_idx, r_idx in zip(yolo_indices, rtdetr_indices):
        iou = cost_matrix[y_idx, r_idx]
        if iou >= iou_thresh:
            y_id = yolo_ids[y_idx]
            r_id = rtdetr_ids[r_idx]
            mapping[y_id] = r_id
            
    return mapping
