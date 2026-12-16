from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
VIDEO_EXT = {".mp4", ".avi", ".mov"}
# Initial screening cutoffs only. They have not been validated for this app's
# users or media distribution; see calibrate.py before using for decisions.
LOW, HIGH = 0.35, 0.65

def load_image(path):
    if Path(path).suffix.lower() not in IMAGE_EXT:
        raise ValueError("Image must be JPG, JPEG or PNG")
    with Image.open(path) as im:  # PIL handles non-ASCII Windows paths
        return ImageOps.exif_transpose(im).convert("RGB")

def verdict(score, fake_label, real_label):
    if score >= HIGH:
        label = fake_label
    elif score <= LOW:
        label = real_label
    else:
        label = "inconclusive"
    return {"classification": label, "detector_score": round(float(score), 4),
            "score_note": "Model score; not a verified probability of authenticity or manipulation.",
            "screening_thresholds": {"lower": LOW, "upper": HIGH,
                                     "status": "initial, not locally validated"}}

def sample_frames(path, interval=1.0, max_frames=60):
    """Yield (seconds, PIL image), spread over the whole video."""
    if Path(path).suffix.lower() not in VIDEO_EXT:
        raise ValueError("Video must be MP4, AVI or MOV")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and np.isfinite(fps) else 25.0
        total = max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 0)
        step = max(1, round(fps * interval), int(np.ceil(total / max_frames)))
        index = count = 0
        while count < max_frames and cap.grab():
            if index % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    count += 1
                    yield index / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            index += 1
    finally:
        cap.release()

def timestamp(seconds):
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:05.2f}"

def summarise(scores, fake_label, real_label, min_fraction=0.2):
    """scores: list of (seconds, detector_score)."""
    if not scores:
        return {"classification": "inconclusive", "reason": "No frames could be analysed"}
    values = np.array([s for _, s in scores])
    fraction = float((values >= HIGH).mean())
    if len(values) >= 3 and fraction >= min_fraction:
        label = fake_label
    elif fraction == 0 and values.mean() <= LOW:
        label = real_label
    else:
        label = "inconclusive"
    return {"classification": label,
            "mean_detector_score": round(float(values.mean()), 4),
            "max_detector_score": round(float(values.max()), 4),
            "suspicious_fraction": round(fraction, 4),
            "frames_analysed": len(values),
            "suspicious_frames": [{"time": timestamp(t), "detector_score": round(s, 4)}
                                  for t, s in scores if s >= HIGH]}
