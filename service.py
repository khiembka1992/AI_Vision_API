import time
import uvicorn
import base64
import numpy as np
import logging
from datetime import datetime
import asyncio
from fastapi import FastAPI, Request
import cv2
from batch_inference import BatchInferenceManager


logging.basicConfig(level=logging.ERROR, format="%(asctime)s - %(levelname)s - %(message)s")

app = FastAPI()

detect_lock = asyncio.Lock()
obb_lock = asyncio.Lock()
seg_lock = asyncio.Lock()

start_date = datetime(2025, 4, 4, 0, 0, 0)
stop_date = datetime(2025, 4, 5, 0, 0, 0)


HollySession = None
HollyBackSession = None

def initialize_holly_sessions():
    global HollySession
    if HollySession is None:
        print("Loading HollySession")
        from Holly import Holly
        HollySession = {}

        HollySession["31-010490A00R015A0-2-Line10", "TOP"] = Holly(r"\\192.168.190.154\e\HLAOI_EXPORTS\31-010490A00R015A0-2",
                                             r"\\192.168.190.154\e\HLAOI_COMPONENTIMAGES\31-010490A00R015A0-2")
        HollySession["31-010490B00R015A0-1-Line10", "TOP"] = Holly(r"\\192.168.190.154\e\HLAOI_EXPORTS\31-010490B00R015A0-1",
                                                    r"\\192.168.190.154\e\HLAOI_COMPONENTIMAGES\31-010490B00R015A0-1")

        HollySession["31-010490A00R015B0-2-Line10", "TOP"] = Holly(r"\\192.168.190.152\f\HLAOI_EXPORTS\31-010490A00R015B0-2",
                                                    r"\\192.168.190.152\e\HLAOI_COMPONENTIMAGES\31-010490A00R015B0-2")
        HollySession["31-010490B00R015B0-1-Line10", "TOP"] = Holly(r"\\192.168.190.152\f\HLAOI_EXPORTS\31-010490B00R015B0-1",
                                                    r"\\192.168.190.152\e\HLAOI_COMPONENTIMAGES\31-010490B00R015B0-1")
        print("Loaded HollySession")


def initialize_holly_back_sessions():
    global HollyBackSession

    if HollyBackSession is None:
        print("Loading HollyBackSession")
        from Holly import HollyBack
        HollyBackSession = {}

        HollyBackSession["31-010490A00R015A0-2-Line10", "TOP"] = HollyBack(r"\\192.168.190.154\e\HLAOI_EXPORTS\31-010490A00R015A0-2",
                                                            r"\\192.168.190.154\e\HLAOI_COMPONENTIMAGES\31-010490A00R015A0-2", start_date, stop_date)
        HollyBackSession["31-010490B00R015A0-1-Line10", "TOP"] = HollyBack(r"\\192.168.190.154\e\HLAOI_EXPORTS\31-010490B00R015A0-1",
                                                            r"\\192.168.190.154\e\HLAOI_COMPONENTIMAGES\31-010490B00R015A0-1", start_date, stop_date)

        HollyBackSession["31-010490A00R015B0-2-Line10", "TOP"] = HollyBack(r"\\192.168.190.152\f\HLAOI_EXPORTS\31-010490A00R015B0-2",
                                                            r"\\192.168.190.152\e\HLAOI_COMPONENTIMAGES\31-010490A00R015B0-2", start_date, stop_date)
        HollyBackSession["31-010490B00R015B0-1-Line10", "TOP"] = HollyBack(r"\\192.168.190.152\f\HLAOI_EXPORTS\31-010490B00R015B0-1",
                                                            r"\\192.168.190.152\e\HLAOI_COMPONENTIMAGES\31-010490B00R015B0-1", start_date, stop_date)
        print("Loaded HollyBackSession")

objectDetectionSession = None
obbObjectDetectionSession = None
segmentationSession = None
defectDetectionSession = None
ocrSession = None
batch_managers = {}
max_batch_size=6
max_wait_seconds=1

def decode_base64_image(base64_image):
    if not base64_image:
        return None
    image_bytes = base64.b64decode(base64_image)
    np_arr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

@app.post('/api/inference')
async def inference(request: Request):
    global objectDetectionSession, obbObjectDetectionSession, segmentationSession, defectDetectionSession, ocrSession
    data = await request.json()
    results = []
    
    try:
        if data["Mode"] == "ObjectDetection":
            if objectDetectionSession is None:
                from ObjectDetection import ObjectDetectionSession
                objectDetectionSession = ObjectDetectionSession(ttl_seconds=3600)

            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            objectDetection = objectDetectionSession.get_session(data["model"])
            classes = list(range(100)) if data["class"] is None else [int(data["class"])]
            resize = data["resize"]
            async with detect_lock:
                results, _ = objectDetection.inference(image,classes,resize)
            return results
        
        elif data["Mode"] == "OBBObjectDetection":
            if obbObjectDetectionSession is None:
                from OBBObjectDetection import OBBObjectDetectionSession
                obbObjectDetectionSession = OBBObjectDetectionSession(ttl_seconds=3600)
            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            obbObjectDetection = obbObjectDetectionSession.get_session(data["model"])
            classes = list(range(100)) if data["class"] is None else [int(data["class"])]
            async with obb_lock:
                results, _ = obbObjectDetection.inference(image,classes, data["full360"])
            return results
        
        elif data["Mode"] == "Segmentation":
            if segmentationSession is None:
                from Segmentation import SegmentationSession
                segmentationSession = SegmentationSession(ttl_seconds=3600)
            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            segmentation = segmentationSession.get_session(data["model"])
            classes = list(range(100)) if data["class"] is None else [int(data["class"])]
            async with seg_lock:
                results, _ = segmentation.inference(image, classes)
            return results
        
        elif data["Mode"] == "DefectDetection":
            if defectDetectionSession is None:
                from DefectDetection import DefectDetectionSession
                defectDetectionSession = DefectDetectionSession(ttl_seconds=3600)
            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            defectDetection = defectDetectionSession.get_session(data["model"])
            results, _ = defectDetection.inference(image, data["threshold"])
            return results

        if data["Mode"] == "OCR":
            if ocrSession is None:
                from OCR import OCRSession
                ocrSession = OCRSession(ttl_seconds=3600)

            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            ocr = ocrSession.get_session(data["det_model"], data["rec_model"])
            classes = list(range(100)) if data["det_class"] is None else [int(data["det_class"])]
            async with detect_lock:
                results, _ = ocr.inference(image, classes)
            # print(f"OCR results: {results}")
            return results
        
        elif data["Mode"] == "Status":
            return {"status": "Running"}
        
        else:
            return {"error": "Invalid Mode"}
    
    except Exception as err:
        import logging
        logging.error(f"Error processing request: {err}")
        return {"error": str(err)}


@app.post('/api/inference_batch')
async def inference_batch(request: Request):
    global objectDetectionSession, obbObjectDetectionSession, segmentationSession, defectDetectionSession, max_batch_size, max_wait_seconds
    data = await request.json()
    results = []
    
    try:
        if data["Mode"] == "ObjectDetection":
            if objectDetectionSession is None:
                from ObjectDetection import ObjectDetectionSession
                objectDetectionSession = ObjectDetectionSession()

            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            objectDetection = objectDetectionSession.get_session(data["model"])
            classes = list(range(100)) if data["class"] is None else [int(data["class"])]

            key = ("ObjectDetection", data["model"], tuple(classes))

            if key not in batch_managers:
                batch_managers[key] = BatchInferenceManager(
                    objectDetection.inference_batch,
                    max_batch_size=max_batch_size,
                    max_wait_seconds=max_wait_seconds
                )

            batch_manager = batch_managers[key]

            result = await batch_manager.infer_one(
                image,
                classes=classes
            )
            return result

        
        if data["Mode"] == "OBBObjectDetection":
            if obbObjectDetectionSession is None:
                from OBBObjectDetection import OBBObjectDetectionSession
                obbObjectDetectionSession = OBBObjectDetectionSession()
            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            obbObjectDetection = obbObjectDetectionSession.get_session(data["model"])
            classes = list(range(100)) if data["class"] is None else [int(data["class"])]

            key = ("OBBObjectDetection", data["model"], tuple(classes))

            if key not in batch_managers:
                batch_managers[key] = BatchInferenceManager(
                    obbObjectDetection.inference_batch,
                    max_batch_size=max_batch_size,
                    max_wait_seconds=max_wait_seconds
                )

            batch_manager = batch_managers[key]

            result = await batch_manager.infer_one(
                image,
                classes=classes
            )
            return result
        
        elif data["Mode"] == "Segmentation":
            if segmentationSession is None:
                from Segmentation import SegmentationSession
                segmentationSession = SegmentationSession()
            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            segmentation = segmentationSession.get_session(data["model"])
            classes = list(range(100)) if data["class"] is None else [int(data["class"])]

            key = ("Segmentation", data["model"], tuple(classes))

            if key not in batch_managers:
                batch_managers[key] = BatchInferenceManager(
                    segmentation.inference_batch,
                    max_batch_size=max_batch_size,
                    max_wait_seconds=max_wait_seconds
                )

            batch_manager = batch_managers[key]

            result = await batch_manager.infer_one(
                image,
                classes=classes
            )
            return result
        
        elif data["Mode"] == "DefectDetection":
            if defectDetectionSession is None:
                from DefectDetection import DefectDetectionSession
                defectDetectionSession = DefectDetectionSession()
            base64_image = data.get('image')
            if base64_image:
                image = decode_base64_image(base64_image)
            else:
                return []
            
            defectDetection = defectDetectionSession.get_session(data["model"])
            results, _ = defectDetection.inference(image, data["threshold"])
            return results

        elif data["Mode"] == "OCR":
            from OCR import MyOCR
            results = MyOCR(data["det_model"], data["rec_model"], data["image"]).predict()
            return results
        
        elif data["Mode"] == "Status":
            return {"status": "Running"}
        
        else:
            return {"error": "Invalid Mode"}
    
    except Exception as err:
        import logging
        logging.error(f"Error processing request: {err}")
        return {"error": str(err)}

@app.get('/api/get_data/{model}/{side}')  
async def get_data(model: str, side: str):
    initialize_holly_sessions()
    if (model, side) in HollySession:
        return HollySession[model, side].get_record()
    return {"error": "Invalid model"}

@app.get('/api/get_data_back/{model}/{side}')  
async def get_data_back(model: str, side: str):
    initialize_holly_back_sessions()
    if (model, side) in HollyBackSession:
        return HollyBackSession[model, side].get_record()
    return {"error": "Invalid model"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8888)
