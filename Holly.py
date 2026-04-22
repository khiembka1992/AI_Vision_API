import os
import time
import base64
import time
import glob
import json
import threading
import time
from datetime import datetime, timedelta
import re
from PIL import Image
from filelock import FileLock

JSON_FILE = "shared_data.json"
LOCK_FILE = "shared_data.json.lock"

def get(key):
    try:
        with FileLock(LOCK_FILE, timeout=5):
            with open(JSON_FILE, "r") as f:
                data = json.load(f)
        return data.get(key, None)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def set(key, value):
    try:
        with FileLock(LOCK_FILE, timeout=5):
            data = {}
            try:
                with open(JSON_FILE, "r") as f:
                    data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            data[key] = value
            with open(JSON_FILE, "w") as f:
                json.dump(data, f, indent=4)
    except Exception as e:
        print(f"Lỗi ghi JSON: {e}")

def get_base64(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()
        with open(image_path, "rb") as image_file:
            base64_string = base64.b64encode(image_file.read()).decode("utf-8")
        return base64_string
    except:
        return None
    
def is_file_fully_written(image_path,  interval=0.5, timeout=2):
    if not os.path.exists(image_path):
        return False
    
    elapsed_time = 0
    prev_size = os.path.getsize(image_path)

    while elapsed_time < timeout:
        time.sleep(interval)
        current_size = os.path.getsize(image_path)
        if current_size == prev_size:
            return True
        prev_size = current_size
        elapsed_time += interval

    return False

class Holly:
    def __init__(self, image_dir: str, component_dir: str):
        self.image_dir = image_dir
        self.component_dir = component_dir
        last_path = self.get_last_path()
        set(self.image_dir + "_last_path", last_path)

    def get_last_path(self):
        current = datetime.now()
        tomorrow = current + timedelta(days=1)
        yesterday = current - timedelta(days=1)
        tomorrow = tomorrow.strftime("%Y_%m_%d")
        current = current.strftime("%Y_%m_%d")
        yesterday = yesterday.strftime("%Y_%m_%d")
       
        # Lấy thời gian của ngày hôm trước
        paths = glob.glob(f"{self.image_dir}\\{tomorrow}\\*side*.jpeg")
        if len(paths) == 0:
            paths = glob.glob(f"{self.image_dir}\\{current}\\*side*.jpeg")
        if len(paths) == 0:
            paths = glob.glob(f"{self.image_dir}\\{yesterday}\\*side*.jpeg")
            
        path = sorted(paths, reverse=True)[0] if len(paths) > 0 else None
        return path
    
    def get_record(self):
        data = {
            'DateTime': '',
            'PanelSN': '',
            'PanelBase64Img': '',
            'PanelImgUrl': '',
            'Components': {},
        }
        current_path = self.get_last_path()
        if current_path is None:
            return {}
        
        last_path = get(self.image_dir + "_last_path")

        if current_path != last_path:
            last_path = current_path
            set(self.image_dir + "_last_path", last_path)

            pattern = r"(\d{4}_\d{2}_\d{2})\\\[(\d{2}_\d{2}_\d{2})\]_\[([a-zA-Z0-9_-]+)\]_"
            match = re.search(pattern, current_path)

            if match:
                datetime = (match.group(1)+match.group(2)).replace("_","")  # YYYY_MM_DD
                sn = match.group(3)    # SN
            else:
                return {}

            data["DateTime"] = datetime
            data["PanelSN"] = sn
        
            if sn == "MarkError":
                return {}

            
            if is_file_fully_written(current_path, interval=0.5, timeout=2):
                data['PanelBase64Img'] = get_base64(current_path)
                if data['PanelBase64Img'] is None:
                    return {}
                data['PanelImgUrl'] = current_path.replace(":","").replace("\\","/")
                   

            component_paths = glob.glob(f"{self.component_dir}/{sn}/*side.jpeg")
            for component_path in component_paths:
                try:
                    component, block = component_path.split("\\")[-1].split(".")[0].split("@")
                    block, error = block.split("_")[0], block.split("_")[1]
                except:
                    print(component_path)
                    continue
                if block not in data["Components"]:
                    data["Components"][block] = {}
                data["Components"][block][component] = error
            print(data["DateTime"], data["PanelSN"], data["PanelImgUrl"], data["Components"])
            return data
        return {}
    

class HollyBack:
    def __init__(self, image_dir: str, component_dir: str, start_date: datetime, stop_date: datetime):
        self.image_dir = image_dir
        self.component_dir = component_dir
        self.start_date = start_date
        self.stop_date = stop_date
        self.paths = self.get_paths()
        self.index = 0
        set(self.image_dir+"_index" , 0)
        set(self.image_dir+"_total", len(self.paths))

    def get_paths(self):
        
        paths = []
        current_date = self.start_date
        while current_date < self.stop_date:
            backday = current_date.strftime("%Y_%m_%d")
            paths.extend(glob.glob(f"{self.image_dir}\\{backday}\\*side*.jpeg"))
            current_date += timedelta(days=1)
            
        paths = sorted(paths)
        new_paths = []
        for path in paths:
            pattern = r"(\d{4}_\d{2}_\d{2})\\\[(\d{2}_\d{2}_\d{2})\]_\[([a-zA-Z0-9_-]+)\]_"
            match = re.search(pattern, path)

            if match:
                year, month, day = match.group(1).split("_")
                hour, minute, second = match.group(2).split("_")
                panel_datetime = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second))

                if self.start_date < panel_datetime < self.stop_date:
                    new_paths.append(path)
            else:
                continue
        
        return new_paths
    
    def get_record(self):
        data = {
            'DateTime': '',
            'PanelSN': '',
            'PanelBase64Img': '',
            'PanelImgUrl': '',
            'Components': {},
        }

        while True:
            index = get(self.image_dir+"_index")
            if index >= len(self.paths):
                return {}
            current_path = self.paths[index]
            # print(current_path)
            set(self.image_dir + "_index" , index+1)
            pattern = r"(\d{4}_\d{2}_\d{2})\\\[(\d{2}_\d{2}_\d{2})\]_\[([a-zA-Z0-9_-]+)\]_"
            match = re.search(pattern, current_path)

            if match:
                datetime = (match.group(1)+match.group(2)).replace("_","")  # YYYY_MM_DD
                sn = match.group(3)    # SN
            else:
                continue
            data["DateTime"] = datetime
            data["PanelSN"] = sn
            if sn == "MarkError":
                return {}
            data['PanelImgUrl'] = current_path.replace(":","").replace("\\","/")

            component_paths = glob.glob(f"{self.component_dir}/{sn}/*side.jpeg")
            for component_path in component_paths:
                try:
                    component, block = component_path.split("\\")[-1].split(".")[0].split("@")
                    block, error = block.split("_")[0], block.split("_")[1]
                except:
                    print(component_path)
                    continue
                if block not in data["Components"]:
                    data["Components"][block] = {}
                data["Components"][block][component] = error
            if len(data["Components"])==0:
                continue
            
            data['PanelBase64Img'] = get_base64(current_path)
            if data['PanelBase64Img'] is None:
                continue
            print(data["DateTime"], data["PanelSN"], data["PanelImgUrl"], data["Components"])
            return data