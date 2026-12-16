"""Frame scoring over time, then merging flagged frames into suspicious segments."""
from pathlib import Path
import cv2
from PIL import Image
from . import common
from .common import sample_frames, timestamp

STRONG = 0.90          # a single frame this high counts as a segment on its own
MAX_REFINE = 120       # cap on extra frames scored during the zoom-in pass

def _frame_at(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) if ok else None

def segment_analysis(path, score_fn, labels, interval=1.0, max_frames=90,
                     refine=True, save_dir=None, tag="frame"):
    """score_fn(PIL image) -> fake score 0-1, or None when the frame can't be judged.
    labels = (whole_video_fake, partial_fake, real)."""
    whole, partial, real = labels
    scores, coarse, flagged_imgs = {}, [], {}
    sampled = 0

    def record(t, img, is_coarse):
        s = score_fn(img)
        if s is None:
            return
        scores[round(t, 2)] = s
        if is_coarse:
            coarse.append(s)
        if s >= common.HIGH and len(flagged_imgs) < 60:
            flagged_imgs[round(t, 2)] = img

    for t, img in sample_frames(path, interval, max_frames):  # pass 1: whole video
        sampled += 1
        record(t, img, True)
    if not scores:
        return {"classification": "not_applicable", "frames_sampled": sampled,
                "reason": "No frame could be judged (e.g. no usable face)"}

    if refine:  # pass 2: re-sample densely around every flagged frame
        step = interval / 4
        todo = sorted({round(t + k * step, 2) for t, s in scores.items()
                       if s >= common.HIGH for k in range(-4, 5)
                       if t + k * step >= 0 and round(t + k * step, 2) not in scores})[:MAX_REFINE]
        cap = cv2.VideoCapture(str(path))
        try:
            for t in todo:
                img = _frame_at(cap, t)
                if img is not None:
                    record(t, img, False)
        finally:
            cap.release()

    segments = []
    for t, s in sorted(scores.items()):
        if s < common.HIGH:
            continue
        if segments and t - segments[-1]["pts"][-1][0] <= interval * 1.01:
            segments[-1]["pts"].append((t, s))
        else:
            segments.append({"pts": [(t, s)]})
    valid = []
    for seg in segments:
        vals = [s for _, s in seg["pts"]]
        if len(vals) >= 2 or max(vals) >= STRONG:
            valid.append({"start": timestamp(seg["pts"][0][0]), "end": timestamp(seg["pts"][-1][0]),
                          "start_s": seg["pts"][0][0], "end_s": seg["pts"][-1][0],
                          "peak_detector_score": round(max(vals), 4),
                          "mean_detector_score": round(sum(vals) / len(vals), 4), "frames": len(vals)})
    fraction = sum(s >= common.HIGH for s in coarse) / len(coarse)
    mean = sum(coarse) / len(coarse)
    if valid and fraction >= 0.7:
        label, scope = whole, "whole_video"
    elif valid:
        label, scope = partial, "segments"
    elif max(coarse) < common.HIGH and mean <= common.LOW:
        label, scope = real, None
    else:
        label, scope = "inconclusive", None

    if save_dir and valid:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        for seg in valid:
            for t, img in flagged_imgs.items():
                if seg["start_s"] <= t <= seg["end_s"]:
                    img.save(Path(save_dir) / f"{tag}_{t:08.2f}s.jpg", quality=92)
    return {"classification": label, "scope": scope,
            "mean_detector_score": round(mean, 4),
            "max_detector_score": round(max(scores.values()), 4), "flagged_fraction": round(fraction, 4),
            "score_note": "Sampled-frame model scores; not verified probabilities.",
            "screening_thresholds": {"lower": common.LOW, "upper": common.HIGH,
                                     "status": "initial, not locally validated"},
            "frames_sampled": sampled, "frames_judged": len(coarse),
            "suspicious_segments": valid,
            "note": f"Segment times are approximate (about +/- {interval:.1f}s)."}

class AIVideoDetector:
    def __init__(self, image_detector):
        self.detector = image_detector

    def analyse(self, path, interval=1.0, max_frames=90, save_dir=None):
        return segment_analysis(
            path, self.detector.score,
            ("likely_ai_generated", "partially_ai_generated_suspected", "likely_real"),
            interval, max_frames, True, save_dir, "ai")
