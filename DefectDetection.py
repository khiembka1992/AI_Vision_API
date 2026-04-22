import os, sys
from torchvision import transforms
import yaml
# Lấy đường dẫn tuyệt đối của thư mục hiện tại
current_dir = os.path.dirname(os.path.abspath(__file__))
rd_dir = os.path.join(current_dir, 'SuperSimpleNet')
sys.path.append(rd_dir)

import copy
import json
from pathlib import Path
from PIL import Image
import torch
from tqdm import tqdm
from model.supersimplenet import SuperSimpleNet
import torch
from torchvision import transforms
import glob
import numpy as np
import cv2
from matplotlib import pyplot as plt
import random
from scipy.ndimage import gaussian_filter
import time
import threading
import torch

import albumentations as A 
from albumentations.pytorch import ToTensorV2

class DefectDetection:
    def __init__(self, model_path: str):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.config_path = model_path.replace(".pt", ".yaml")
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            self.imgsz = self.config["imgsz"]
            self.anomaly_map_min = self.config["anomaly_map_min"]
            self.anomaly_map_max = self.config["anomaly_map_max"]
            self.score_min = self.config["score_min"]
            self.score_max = self.config["score_max"]
            print(self.imgsz)
        self.last_call = time.time()


        config = {
            "wandb_project": "icpr",
            "datasets_folder": Path("/content/datasets"),
            "num_workers": 1,
            "setup_name": "superSimpleNet",
            "backbone": "wide_resnet50_2",
            "layers": ["layer2", "layer3"],
            "patch_size": 3,
            "noise": True,
            "perlin": True,
            "no_anomaly": "empty",
            "bad": True,
            "overlap": False,
            "noise_std": 0.015,
            "perlin_thr": 0.6,
            "image_size": (self.imgsz, self.imgsz),
            "seed": 456654,
            "batch": 20,
            "epochs": 300,
            "flips": True,
            "seg_lr": 0.0002,
            "dec_lr": 0.0002,
            "adapt_lr": 0.0001,
            "gamma": 0.4,
            "stop_grad": False,
            "clip_grad": True,
            "eval_step_size": 1,
            "results_save_path": Path("./results"),
        }
        self.model = SuperSimpleNet(image_size=config["image_size"], config=config)
        print(f"Loading {model_path}")
        ckp = torch.load(model_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(ckp, strict=False)
        self.model.to(self.device)
        self.model.eval()
        
        self.data_transform = A.Compose([
            A.Resize(height=self.imgsz, width=self.imgsz),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()])

    def inference(self, input_image: np.ndarray, threshold: int) -> np.ndarray:
        self.last_call = time.time()
        cv2.imwrite("defect_image.png", input_image)
        draw_image = input_image.copy()
        h,w,_ = input_image.shape
        image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
        image = image / 255.0
        image = self.data_transform(image=image)["image"]
        images = image.unsqueeze(0)

        with torch.no_grad():
            images = images.to(self.device)
            anomaly_map, anomaly_score = self.model.forward(images)
            score = torch.sigmoid(anomaly_score)
            anomaly_map = anomaly_map[0][0].cpu().numpy()
            score = score[0].cpu().numpy()
            score = (score - self.score_min) / (self.score_max - self.score_min)
            anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            temp = 255*(anomaly_map - self.anomaly_map_min)/(self.anomaly_map_max - self.anomaly_map_min)
            temp = np.clip(temp, 0, 255)
            temp = temp.astype(np.uint8)
            resize = cv2.resize(temp, (w, h))
            heatmap = cv2.applyColorMap(resize, cv2.COLORMAP_JET)
            cv2.imwrite("defect_heatmap.png", heatmap)
        threshImg = np.zeros((h, w), dtype=np.uint8)
        threshImg[resize < threshold] =0
        threshImg[resize >= threshold] = 255
        contours, hierarchy = cv2.findContours(threshImg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        list_contour = []
        for cnt in contours:
            list_p = []
            for p in cnt:
                list_p.append({"X":int(p[0][0]),"Y":int(p[0][1])})
            list_contour.append(list_p)

        cv2.drawContours(draw_image,contours,-1,(0,0,255), 1)
        cv2.imwrite("defect_result.png", draw_image)

        return {"Score":score.item(), "ContourListPoint":list_contour}, draw_image

    

class DefectDetectionSession:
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

    def get_session(self, model: str) -> DefectDetection:
        model_path = os.path.join("C:\\GoldenEyeSE\\ModelAIs\\DefectDetection", model +".pt")
        with self.lock:
            if model_path not in self.sessions:
                print(f"[SessionManager] Create: {model_path}")
                self.sessions[model_path] = DefectDetection(model_path)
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
    model = DefectDetection(r"Models\DefectDetection\16-001856.pt")
    image_path = r"Images\anomaly.png"

    image = cv2.imread(image_path)
    res, out_image = model.inference(image, 180)
    print(res)
    cv2.imshow("Image",cv2.resize(out_image, dsize=(0,0), fx=5, fy=5))
    cv2.waitKey(0)
