import numpy as np
from ultralytics import YOLO
from typing import List
import math
import os
import cv2
import yaml
import time
import threading
import torch

def rotate_point(point, center, angle_deg):
    angle_rad = math.radians(angle_deg)
    x, y = point
    cx, cy = center
    x_new = math.cos(angle_rad) * (x - cx) - math.sin(angle_rad) * (y - cy) + cx
    y_new = math.sin(angle_rad) * (x - cx) + math.cos(angle_rad) * (y - cy) + cy
    return (x_new, y_new)

class Classification:

    def __init__(self, model_path: str):
        print(f"Loading {model_path}")
        self.model = YOLO(model_path, task="cls")
        self.config_path = model_path.replace(".pt", ".yaml")
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            self.imgsz = self.config["imgsz"]
            print(self.imgsz)
        self.last_call = time.time()

    def convert_angle(self, xywhr):
        x, y, w, h, angle = xywhr[0].item(), xywhr[1].item(), xywhr[2].item(), xywhr[3].item(), math.degrees(xywhr[4].item())

        if 1/1.5<w/h<1.5:
            if angle > 45:
                return x, y, h, w, angle - 90  # Swap width-height & giảm 90°
            else:
                return x, y, w, h, angle
        else:
            if w >= h:
                return x, y, w, h, angle
            else:
                return x, y, h, w, angle - 90  # Swap width-height & giảm 90°
    
    def inference(self, input_image: np.ndarray) -> List[dict]:
        self.last_call = time.time()
        cv2.imwrite("classify_image.png", input_image)
        draw_image = input_image.copy()
        h, w, _ = input_image.shape
        result = self.model.predict(input_image, imgsz = self.imgsz, iou=1, conf=0.3, verbose= False)[0]

        cls_results = {}
        if result.probs is None:
            return cls_results
        cv2.putText(draw_image, f"{result.probs.top1}: {result.probs.top1conf:.1f}", (int(0), int(h-2)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
        cv2.imwrite("classify_result.png", draw_image)
        cls_results = {"Scores":result.probs.data.tolist()}
        return cls_results, draw_image
    
    def inference_batch(self, input_images: List[np.ndarray], classes: List[int]) -> List[List[dict]]:
        self.last_call = time.time()
        results = self.model.predict(input_images, imgsz = self.imgsz, iou=1, conf=0.3, verbose= True)
        cls_results = []
        for result in results:
            if result.probs is None:
                cls_results.append([])
                continue
            
            image_result = {"Scores":result.probs.data.tolist()}
            cls_results.append(image_result)
        return cls_results

class ClassificationSession:
    def __init__(self, ttl_seconds=600, cleanup_interval=60):
        self.sessions={}
        self.ttl = ttl_seconds
        self.cleanup_interval = cleanup_interval
        self.lock = threading.Lock()

        self._stop_event = threading.Event()
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            daemon=True
        )
        self._cleanup_thread.start()

    def get_session(self, model: str) -> Classification:
        model_path = os.path.join("C:\\GoldenEyeSE\\ModelAIs\\Classification", model +".pt")
        with self.lock:
            if model_path not in self.sessions:
                print(f"[SessionManager] Create: {model_path}")
                self.sessions[model_path] = Classification(model_path)
            return self.sessions[model_path]
        
    def _cleanup_loop(self):
        while not self._stop_event.is_set():
            time.sleep(self.cleanup_interval)
            self._cleanup_expired()

    def _cleanup_expired(self):
        now = time.time()
        expired = []

        with self.lock:
            for path, session in self.sessions.items():
                if now - session.last_call > self.ttl:
                    expired.append(path)

            for path in expired:
                print(f"[SessionManager] Release: {path}")
                del self.sessions[path]

        if expired:
            torch.cuda.empty_cache()

if __name__=="__main__":
    model = Classification(r"Models\Classification\BGA.pt")
    image_path = "00_180.png"
    image = cv2.imread(image_path)
    res, out_image = model.inference(image)
