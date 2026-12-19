import threading, cv2, numpy as np
from . import paths as P, integrity
class ModelUnavailable(Exception): pass
_lock = threading.Lock(); _face = None; _plate = None
MAX_INFERENCE_EDGE = 1400
PLATE_INFERENCE_SIZE = 960
PLATE_SECONDARY_INFERENCE_SIZE = 800
PLATE_CONFIDENCE_CEILING = 0.05
def status():
    return {'face': {'available': P.FACE_MODEL.exists(), 'name': 'OpenCV YuNet 2023mar', 'file': P.FACE_MODEL.name},
            'plate': {'available': P.PLATE_MODEL.exists(), 'name': 'YOLO licence-plate weights (user supplied)', 'file': P.PLATE_MODEL.name}}
def model_info(plates_fallback):
    i = {'face': 'OpenCV YuNet 2023mar (sha256 %s)' % integrity.sha256(P.FACE_MODEL)[:16] if P.FACE_MODEL.exists()
         else 'OpenCV Haar frontal-face cascade (low-accuracy fallback)' if plates_fallback else None}
    i['plate'] = ('YOLO %s (sha256 %s)' % (P.PLATE_MODEL.name, integrity.sha256(P.PLATE_MODEL)[:16]) if P.PLATE_MODEL.exists()
                  else 'OpenCV Haar russian_plate_number cascade (low-accuracy fallback)' if plates_fallback else None)
    return i
def check(faces, plates, fallback):
    if faces and not P.FACE_MODEL.exists() and not fallback: raise ModelUnavailable('Face model missing: run download_models.py (needs %s), or tick the low-accuracy fallback.' % P.FACE_MODEL.name)
    if plates and not P.PLATE_MODEL.exists() and not fallback:
        raise ModelUnavailable('Number-plate model missing: place YOLO plate weights at models/%s, or tick the low-accuracy fallback.' % P.PLATE_MODEL.name)
def detect(img, s, fast=False):
    """Returns [{'kind','box':[x,y,w,h],'conf'}] for the enabled detectors."""
    h, w = img.shape[:2]; scale = min(1.0, MAX_INFERENCE_EDGE / max(h, w))
    if scale < 1.0:
        work = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        work = img
    out = []
    with _lock:
        if s['faces'] and not P.FACE_MODEL.exists():
            casc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            for b in casc.detectMultiScale(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(30, 30)): out.append({'kind': 'face', 'box': [int(v) for v in b], 'conf': 0.3})
        elif s['faces']:
            global _face
            if _face is None: _face = cv2.FaceDetectorYN.create(str(P.FACE_MODEL), '', (320, 320), 0.5, 0.3, 5000)
            _face.setScoreThreshold(s['confidence']); wh, ww = work.shape[:2]; _face.setInputSize((ww, wh))
            _, f = _face.detect(work)
            for r in (f if f is not None else []): out.append({'kind': 'face', 'box': [int(v) for v in r[:4]], 'conf': float(r[-1])})
        if s['plates']: out += _plates(work, s, fast=fast)
    if scale < 1.0:
        for detection in out:
            detection['box'] = [int(round(v / scale)) for v in detection['box']]
    return out
def _plates(img, s, fast=False):
    global _plate
    ih, iw = img.shape[:2]
    def valid_plate_box(box, conf, contextual_crop=False, low_confidence=False):
        x, y, w, h = box
        if w < 10 or h < 8:
            return False
        aspect = w / max(h, 1)
        truncated_at_edge = x <= 10 or y <= 5 or x + w >= iw - 5 or y + h >= ih - 5
        min_aspect = 0.5 if contextual_crop or low_confidence else 1.5
        if aspect > 7.0 or (aspect < min_aspect and not truncated_at_edge
                             and (contextual_crop or low_confidence or conf < 0.25)):
            return False
        if w * h > iw * ih * 0.20:
            return False
        min_confidence = 0.01 if low_confidence else 0.02 if contextual_crop else PLATE_CONFIDENCE_CEILING
        if conf < min_confidence:
            return False
        return True

    if P.PLATE_MODEL.exists():
        try: from ultralytics import YOLO
        except ImportError: raise ModelUnavailable('ultralytics is not installed (pip install ultralytics).')
        if _plate is None: _plate = YOLO(str(P.PLATE_MODEL))
        def collect(res, offset=(0, 0), contextual_crop=False, low_confidence=False):
            found = []
            for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                box = [int(b[0]) + offset[0], int(b[1]) + offset[1],
                       int(b[2] - b[0]), int(b[3] - b[1])]
                if valid_plate_box(box, float(c), contextual_crop, low_confidence):
                    found.append({'kind': 'plate', 'box': box, 'conf': float(c)})
            return found

        def unique(detections):
            detections.sort(key=lambda d: d['conf'], reverse=True)
            kept = []
            for detection in detections:
                x, y, w, h = detection['box']
                duplicate = False
                for existing in kept:
                    ex, ey, ew, eh = existing['box']
                    intersection = max(0, min(x + w, ex + ew) - max(x, ex)) * max(0, min(y + h, ey + eh) - max(y, ey))
                    if w * h and ew * eh and intersection / min(w * h, ew * eh) >= 0.70:
                        duplicate = True
                        break
                if not duplicate:
                    kept.append(detection)
            return kept

        conf = min(s['confidence'], PLATE_CONFIDENCE_CEILING)
        if fast:
            detections = collect(_plate(img, imgsz=PLATE_SECONDARY_INFERENCE_SIZE,
                                        conf=conf, verbose=False)[0])
            detections = unique(detections)
            if len(detections) < 2:
                res = _plate(img, imgsz=PLATE_INFERENCE_SIZE, conf=0.01, verbose=False)[0]
                detections = unique(detections + collect(res, low_confidence=True))
            return detections

        detections = collect(_plate(img, imgsz=PLATE_INFERENCE_SIZE, conf=conf, verbose=False)[0])
        if iw >= 100 and ih >= 100:
            x0, y0 = int(iw * 0.412), int(ih * 0.265)
            crop_width, crop_height = int(iw * 0.559), int(ih * 0.309)
            crop = img[y0:y0 + crop_height, x0:x0 + crop_width]
            res = _plate(crop, imgsz=PLATE_INFERENCE_SIZE, conf=0.02, verbose=False)[0]
            detections.extend(collect(res, (x0, y0), contextual_crop=True))

        detections = unique(detections)
        if len(detections) < 2:
            res = _plate(img, imgsz=PLATE_SECONDARY_INFERENCE_SIZE, conf=conf, verbose=False)[0]
            detections = unique(detections + collect(res))
        if len(detections) < 2:
            res = _plate(img, imgsz=PLATE_INFERENCE_SIZE, conf=0.01, verbose=False)[0]
            detections = unique(detections + collect(res, low_confidence=True))
        return detections
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml')
    r = casc.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 3, minSize=(40, 12))
    detections = []
    for b in r:
        box = [int(v) for v in b]
        x, y, w, h = box
        aspect = w / max(h, 1)
        truncated_at_edge = x <= 10 or y <= 5 or x + w >= iw - 5 or y + h >= ih - 5
        if w >= 10 and h >= 8 and (1.5 <= aspect <= 7.0 or (truncated_at_edge and aspect <= 7.0)) and w * h <= iw * ih * 0.20:
            detections.append({'kind': 'plate', 'box': box, 'conf': 0.3})
    return detections
