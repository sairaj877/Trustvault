import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from .common import load_image, verdict

ROOT = Path(__file__).resolve().parent.parent
GEND_REPO = ROOT / "third_party" / "GenD"
YUNET = ROOT / "weights" / "face_detection_yunet_2023mar.onnx"
FAKE, REAL = "likely_deepfake", "no_manipulation_detected"

class DeepfakeDetector:
    def __init__(self, model_id="yermandy/GenD_CLIP_L_14", device=None):
        if not GEND_REPO.exists() or not YUNET.exists():
            raise FileNotFoundError("Clone GenD and download YuNet first (see setup commands)")
        sys.path.insert(0, str(GEND_REPO))
        from src.hf.modeling_gend import GenD
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GenD.from_pretrained(model_id).to(self.device).eval()
        self.faces = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.8)

    def crop_faces(self, image):
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        scale = min(1.0, 1280 / max(h, w))
        small = cv2.resize(bgr, (round(w * scale), round(h * scale))) if scale < 1 else bgr
        self.faces.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.faces.detect(small)
        crops = []
        for row in [] if found is None else found:
            x, y, fw, fh = row[:4] / scale
            if min(fw, fh) < 40:  # too small to judge
                continue
            cx, cy, half = x + fw / 2, y + fh / 2, max(fw, fh) * 1.3 / 2
            crops.append(image.crop((max(0, int(cx - half)), max(0, int(cy - half)),
                                     min(w, int(cx + half)), min(h, int(cy + half)))))
        return crops

    def score(self, image):
        """Highest fake score over all faces, or None if there is no usable face."""
        crops = self.crop_faces(image)
        if not crops:
            return None, 0
        x = torch.stack([self.model.feature_extractor.preprocess(c) for c in crops])
        with torch.inference_mode():
            probs = self.model(x.to(self.device)).softmax(dim=-1)
        return probs[:, 1].max().item(), len(crops)  # class 1 = fake

    def analyse_image(self, path):
        score, n = self.score(load_image(path))
        if score is None:
            return {"classification": "not_applicable", "reason": "No usable face detected"}
        return {**verdict(score, FAKE, REAL), "faces": n}

    def analyse_video(self, path, interval=1.0, max_frames=90, save_dir=None):
        from .video_detector import segment_analysis
        return segment_analysis(
            path, lambda img: self.score(img)[0],
            (FAKE, "partial_manipulation_suspected", REAL),
            interval, max_frames, True, save_dir, "deepfake")
