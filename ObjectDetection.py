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

class ObjectDetection:

    def __init__(self, model_path: str):
        print(f"Loading {model_path}")
        self.model = YOLO(model_path, task="detect")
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
    
    def inference(self, input_image: np.ndarray, classes: List[int], resize: bool = False) -> List[dict]:
        self.last_call = time.time()
        cv2.imwrite("detect_image.png", input_image)
        draw_image = input_image.copy()

        scaleX, scaleY = 1, 1
        if resize:
            scaleX = self.imgsz / input_image.shape[1]
            scaleY = self.imgsz / input_image.shape[0]
            input_image = cv2.resize(input_image, (self.imgsz, self.imgsz))

        if classes is None or len(classes) == 0:
            result = self.model.predict(input_image, imgsz = self.imgsz, iou=0.7, conf=0.3, verbose= True)[0]
        else:
            result = self.model.predict(input_image, imgsz = self.imgsz, iou=0.7, classes=classes, conf=0.3, verbose= True)[0]
        
        detect_results = []
        if result.boxes is None:
            cv2.imwrite("detect_result.png", draw_image)
            return detect_results, draw_image
        
        for cls, conf, xywh in zip(result.boxes.cls, result.boxes.conf, result.boxes.xywh):
            x, y, w, h = xywh
            x /= scaleX
            y /= scaleY
            w /= scaleX
            h /= scaleY
                      
            detect_results.append({"X":float(x),"Y":float(y),"Width":float(w),
                            "Height":float(h), "Score":float(conf),"Class":int(cls)})
            
            cv2.rectangle(draw_image, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (0, 255, 0), 1)
            cv2.putText(draw_image, f"{conf:.1f}", (int(0), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
        cv2.imwrite("detect_result.png", draw_image)
        return detect_results, draw_image

    def inference_batch(self, input_images: List[np.ndarray], classes: List[int]) -> List[List[dict]]:
        print(len(input_images), classes)
        self.last_call = time.time()
        if classes is None or len(classes) == 0:
            results = self.model.predict(input_images, imgsz = self.imgsz, iou=0.7, conf=0.3, verbose= True)
        else:
            results = self.model.predict(input_images, imgsz = self.imgsz, iou=0.7, classes=classes, conf=0.3, verbose= True)
        
        detect_results = []

        for result in results:
            if result.boxes is None:
                detect_results.append([])
                continue

            image_result = []
            
            for cls, conf, xywh in zip(result.boxes.cls, result.boxes.conf, result.boxes.xywh):
                x, y, w, h = xywh
                        
                image_result.append({"X":float(x),"Y":float(y),"Width":float(w),
                                "Height":float(h), "Score":float(conf),"Class":int(cls)})
            detect_results.append(image_result)
        return detect_results
    
class ObjectDetectionSession:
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

    def get_session(self, model: str) -> ObjectDetection:
        model_path = os.path.join("C:\\GoldenEyeSE\\ModelAIs\\ObjectDetection", model +".pt")
        with self.lock:
            if model_path not in self.sessions:
                print(f"[SessionManager] Create: {model_path}")
                self.sessions[model_path] = ObjectDetection(model_path)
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
    model = ObjectDetection(r"D:\Project\Dataset\SMTConyAOI\S10\DET_POLARITY_31-010490_V1\train\run\train\weights\best.pt")
    image_path = r"D:\Project\Dataset\SMTConyAOI\S10\DET_POLARITY_31-010490_V1\04\14-005199\20250704104515__U1000@1_2.png"

    for angle in [180, 0]:
        image = cv2.imread(image_path)
        height, width = image.shape[:2]
        center = (width / 2, height / 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(image, rotation_matrix, (width, height))
        res, out_image = model.inference(image, classes=[4])
        print(angle, res)  
