from paddleocr import TextRecognition
import cv2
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

class OCR:
    def __init__(self, ocr_det_model_path: str, ocr_rec_model_path: str):
        print(f"Loading {(ocr_det_model_path, ocr_rec_model_path)}")
        self.ocr_det_model = YOLO(ocr_det_model_path, task="detect")
        self.ocr_det_config_path = ocr_det_model_path.replace(".pt", ".yaml")
        with open(self.ocr_det_config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            self.imgsz = self.config["imgsz"]
            print(self.imgsz)
        self.ocr_rec_model = TextRecognition(model_dir=ocr_rec_model_path, device="gpu")
        self.last_call = time.time()
    
    def inference(self, input_image: np.ndarray, classes: List[int]) -> List[dict]:
        self.last_call = time.time()
        cv2.imwrite("ocr_image.png", input_image)
        draw_image = input_image.copy()
        
        if classes is None or len(classes) == 0:
            result = self.ocr_det_model.predict(input_image, imgsz = self.imgsz, iou=0.7, conf=0.3, verbose= True)[0]
        else:
            result = self.ocr_det_model.predict(input_image, imgsz = self.imgsz, iou=0.7, classes=classes, conf=0.3, verbose= True)[0]

        ocr_results = []
        if result.boxes is None:
            cv2.imwrite("ocr_result.png", draw_image)
            return ocr_results, draw_image
        
        for cls, conf, xywh in zip(result.boxes.cls, result.boxes.conf, result.boxes.xywh):
            x, y, w, h = xywh

            crop_img = input_image[int(y-h/2):int(y+h/2), int(x-w/2):int(x+w/2)]
            res = self.ocr_rec_model.predict(input=crop_img, batch_size=1)[0]

            result = {
                "Text":res['rec_text'],
                "Score":res['rec_score'],
                "BoundingBox": {"X":float(x),"Y":float(y),"Width":float(w), "Height":float(h), "Score":float(conf),"Class":int(cls)}
            }

            ocr_results.append(result)
            
            cv2.rectangle(draw_image, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (0, 255, 0), 1)
            cv2.putText(draw_image, f"{res['rec_text']}:{res['rec_score']:.2f}", (int(0), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
        cv2.imwrite("ocr_result.png", draw_image)

        return ocr_results, draw_image

class OCRSession:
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

    def get_session(self, ocr_det: str, ocr_rec: str) -> OCR:
        ocr_det_model_path = os.path.join(r"C:\GoldenEyeSE\ModelAIs\OCRDetection", ocr_det +".pt")
        ocr_rec_model_path = os.path.join(r"C:\GoldenEyeSE\ModelAIs\OCRRecognition", ocr_rec)

        with self.lock:
            if (ocr_det_model_path, ocr_rec_model_path) not in self.sessions:
                print(f"[SessionManager] Create: {(ocr_det_model_path, ocr_rec_model_path)}")
                self.sessions[(ocr_det_model_path, ocr_rec_model_path)] = OCR(ocr_det_model_path, ocr_rec_model_path)
            return self.sessions[(ocr_det_model_path, ocr_rec_model_path)]
    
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
    model = OCR(r"C:\GoldenEyeSE\ModelAIs\OCRDetection\DET_TXT_CPN.pt",
                r"C:\GoldenEyeSE\ModelAIs\OCRRecognition\PP-OCRv5_server_rec_infer")
    image_path = r"Images\BGA.png"
    image = cv2.imread(image_path)
    res, out_image = model.inference(image, classes=[0,1,2,3,4,5,6,7,8,9])
    print(res)
