import json
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from .common import load_image, verdict

REPO = "Thermostatic/community-forensics-frontier-detector-2026-08"
ONNX_FILE = "community_forensics_frontier_fp16.onnx"
INTERCEPT = -0.7403357915937764  # frozen calibration from the model card (threshold 0.65)
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

def _find_norm(cfg):
    """Look for a 3-value mean and std anywhere in config.json."""
    found = {}
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                lk = k.lower()
                if isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
                    if "mean" in lk: found["mean"] = v
                    if "std" in lk: found["std"] = v
                walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(cfg)
    return (found["mean"], found["std"]) if len(found) == 2 else None

class AIImageDetector:
    """Community Forensics fine-tuned on recent generators (ONNX, CPU)."""
    def __init__(self):
        import onnxruntime as ort
        cfg = json.load(open(hf_hub_download(REPO, "config.json"), encoding="utf-8"))
        norm = _find_norm(cfg)
        if norm is None:
            print("WARNING: no mean/std in config.json, using ImageNet values. Config keys:", list(cfg))
            norm = IMAGENET
        self.mean = np.array(norm[0], dtype=np.float32)
        self.std = np.array(norm[1], dtype=np.float32)
        self.session = ort.InferenceSession(hf_hub_download(REPO, ONNX_FILE),
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def score(self, image):
        """Calibrated score (0-1) that the image is AI-generated. 0.65 = model's decision point."""
        w, h = image.size
        scale = 440 / min(w, h)
        im = image.resize((max(440, round(w * scale)), max(440, round(h * scale))),
                          Image.Resampling.BILINEAR)
        left, top = (im.width - 384) // 2, (im.height - 384) // 2
        arr = np.asarray(im.crop((left, top, left + 384, top + 384)), dtype=np.float32) / 255
        x = ((arr - self.mean) / self.std).transpose(2, 0, 1)[None].astype(np.float32)
        logit = float(np.ravel(self.session.run(None, {self.input_name: x})[0])[0])
        return float(1 / (1 + np.exp(-(logit + INTERCEPT))))

    def analyse(self, path):
        return verdict(self.score(load_image(path)), "likely_ai_generated", "likely_real")
