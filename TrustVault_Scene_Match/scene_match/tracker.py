"""Stage 1: detect and track objects, save an annotated video and trajectories."""
from pathlib import Path

import cv2
import imageio
from ultralytics import YOLO
import numpy as np
from PIL import Image, ImageOps

import config


_MODEL = None

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff",
    ".jfif", ".heic", ".heif",
}


def colour(track_id):
    return (track_id * 67 % 255, track_id * 131 % 255, track_id * 199 % 255)


def analyse(video_path, out_path):
    if Path(video_path).suffix.lower() in IMAGE_EXTENSIONS:
        return analyse_image(video_path, out_path)
    return analyse_video(video_path, out_path)


def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO(config.MODEL)
    return _MODEL


def _resize_frame(frame, max_size=config.MAX_FRAME_SIZE):
    height, width = frame.shape[:2]
    scale = min(1.0, max_size / max(height, width))
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (round(width * scale), round(height * scale)),
                      interpolation=cv2.INTER_AREA)


def perceptual_hash(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coefficients = cv2.dct(resized.astype(np.float32))[:8, :8].flatten()
    median = np.median(coefficients[1:])
    value = 0
    for bit in coefficients > median:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def analyse_image(image_path, out_path):
    try:
        pil_image = Image.open(str(image_path))
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        frame = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    except Exception as error:
        raise ValueError("Could not open the image file.") from error

    frame = _resize_frame(frame)
    height, width = frame.shape[:2]
    image_hash = perceptual_hash(frame)
    model = _model()
    result = model.predict(
        frame, classes=config.CLASSES, conf=config.IMAGE_CONFIDENCE,
        imgsz=config.IMAGE_SIZE, verbose=False,
    )[0]
    tracks = {}
    if result.boxes is not None:
        for box, cls, conf in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.cls.int().tolist(),
                result.boxes.conf.tolist()):
            x1, y1, x2, y2 = map(int, box)
            if x2 <= x1 or y2 <= y1:
                continue
            track_id = len(tracks) + 1
            label = model.names[cls]
            tracks[track_id] = {
                "id": track_id,
                "label": label,
                "points": [{
                    "t": 0.0, "x": (x1 + x2) / 2, "y": y2,
                    "box": [x1, y1, x2, y2],
                }],
            }
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour(track_id), 2)
            cv2.putText(frame, f"{label} {track_id}", (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour(track_id), 2)

    cv2.imwrite(str(out_path), frame)
    return {
        "width": width,
        "height": height,
        "fps": 1,
        "duration": 1.0,
        "tracks": list(tracks.values()),
        "media_type": "image",
        "perceptual_hash": image_hash,
    }


def analyse_video(video_path, out_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the video file. Try a common MP4, MOV, AVI, MKV or WebM file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / config.TARGET_FPS))
    model = _model()
    writer = imageio.get_writer(str(out_path), fps=fps / step, codec="libx264")
    tracks, frame_hashes, index, width, height = {}, [], 0, 0, 0

    try:
        while index < fps * config.MAX_SECONDS:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step:
                index += 1
                continue

            time = index / fps
            frame = _resize_frame(frame)
            height, width = frame.shape[:2]
            frame_hashes.append(perceptual_hash(frame))
            result = model.track(
                frame, persist=True, tracker=config.TRACKER, classes=config.CLASSES,
                conf=config.CONFIDENCE, imgsz=config.IMG_SIZE, verbose=False,
            )[0]

            if result.boxes.id is not None:
                for box, tid, cls in zip(result.boxes.xyxy.tolist(),
                                         result.boxes.id.int().tolist(),
                                         result.boxes.cls.int().tolist()):
                    x1, y1, x2, y2 = map(int, box)
                    label = model.names[cls]
                    track = tracks.setdefault(tid, {"id": tid, "label": label, "points": []})
                    if "hist" not in track and x2 > x1 and y2 > y1:  # clothing / body colour
                        hsv = cv2.cvtColor(frame[y1:y2, x1:x2].copy(), cv2.COLOR_BGR2HSV)
                        h = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).flatten()
                        track["hist"] = (h / max(h.sum(), 1)).tolist()
                    # Foot point: where the object touches the ground (used in stage 3)
                    track["points"].append({
                        "t": round(time, 3), "x": (x1 + x2) / 2, "y": y2,
                        "box": [x1, y1, x2, y2],
                    })
                    cv2.rectangle(frame, (x1, y1), (x2, y2), colour(tid), 2)
                    cv2.putText(frame, f"{label} {tid}", (x1, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour(tid), 2)

            # H.264 needs even dimensions
            even = frame[: height - height % 2, : width - width % 2]
            writer.append_data(cv2.cvtColor(even, cv2.COLOR_BGR2RGB))
            index += 1
    finally:
        cap.release()
        writer.close()
        predictor = getattr(model, "predictor", None)
        for tracker in getattr(predictor, "trackers", []):
            tracker.reset()

    if index == 0:
        raise ValueError("The video has no readable frames.")

    kept = [t for t in tracks.values() if len(t["points"]) >= config.MIN_TRACK_POINTS]
    return {
        "width": width, "height": height, "fps": fps,
        "duration": round(index / fps, 2), "tracks": kept, "media_type": "video",
        "frame_hashes": frame_hashes,
    }
