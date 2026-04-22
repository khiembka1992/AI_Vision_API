import argparse
import time
import cv2
import os
import numpy as np
import yaml
from typing import List
import time
import threading
import torch
from ultralytics import YOLO

class Segmentation:
    def __init__(self, model_path: str):
        print(f"Loading {model_path}")
        self.model = YOLO(model_path, task="segment")
        self.config_path = model_path.replace(".pt", ".yaml")
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            self.imgsz = self.config["imgsz"]
            print(self.imgsz)
        self.last_call = time.time()
        
    def inference(self, input_image: np.ndarray, classes: List[str]) -> List:
        self.last_call = time.time()
        cv2.imwrite("segment_image.png", input_image)
        draw_image = input_image.copy()
        if classes is None or len(classes) == 0:
            result = self.model.predict(input_image, imgsz = self.imgsz, iou=0.1, conf=0.01, verbose= True)[0]
        else:
            result = self.model.predict(input_image, imgsz = self.imgsz, iou=0.1, classes=classes, conf=0.01, verbose= True)[0]


        seg_results = []
        if result.masks ==  None:
            cv2.imwrite("segment_result.png", draw_image)
            return seg_results, draw_image
        
        # cv2.imshow("result", result.plot())
        for cls, conf, xy in zip(result.boxes.cls, result.boxes.conf, result.masks.xy):
            points = []
            for p in xy:
                points.append({"X":int(p[0]),"Y":int(p[1])})
            seg_results.append({"Points": points, "Score":float(conf), "Class":int(cls)})
            cv2.polylines(draw_image, [xy.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=1)
            cv2.putText(draw_image, f"{conf:.1f}", (int(xy[0][0]), int(xy[0][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
                
        cv2.imwrite("segment_result.png", draw_image)
        return seg_results, draw_image
    
    def inference_batch(self, input_images: List[np.ndarray], classes: List[str]) -> List:
        self.last_call = time.time()
        if classes is None or len(classes) == 0:
            results = self.model.predict(input_images, imgsz = self.imgsz, iou=0.1, conf=0.01, verbose= True)
        else:
            results = self.model.predict(input_images, imgsz = self.imgsz, iou=0.1, classes=classes, conf=0.01, verbose= True)

        seg_results = []
        for result in results:
            if result.masks ==  None:
                seg_results.append([])
                continue

            image_result = []
            for cls, conf, xy in zip(result.boxes.cls, result.boxes.conf, result.masks.xy):
                points = []
                for p in xy:
                    points.append({"X":int(p[0]),"Y":int(p[1])})
                image_result.append({"Points": points, "Score":float(conf), "Class":int(cls)})
            seg_results.append(image_result)
        return seg_results

class SegmentationSession:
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

    def get_session(self, model: str) -> Segmentation:
        model_path = os.path.join("C:\\GoldenEyeSE\\ModelAIs\\Segmentation", model +".pt")
        with self.lock:
            if model_path not in self.sessions:
                print(f"[SessionManager] Create: {model_path}")
                self.sessions[model_path] = Segmentation(model_path)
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
    model = Segmentation(r"Models\Segmentation\SMT.pt")
    image_path = "object_image.png"

    for angle in [-180, -135, -90 , -45, 0, 45, 90, 135, 180]:
        image = cv2.imread(image_path)
        height, width = image.shape[:2]
        center = (width / 2, height / 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(image, rotation_matrix, (width, height))
        res, out_image = model.inference(image, classes=None)
        print(res)
        # cv2.imshow("Image",cv2.resize(out_image, dsize=(0,0), fx=5, fy=5))
        # cv2.waitKey(0)