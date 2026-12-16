import logging
from pathlib import Path
from .common import IMAGE_EXT, VIDEO_EXT

FAKE = {"likely_ai_generated", "partially_ai_generated_suspected", "likely_deepfake",
        "partial_manipulation_suspected"}
REAL = {"likely_real", "no_manipulation_detected"}

class MediaAnalyzer:
    """Image/video AI-generation check + deepfake check, with segment localisation for video."""
    def __init__(self):
        self._ai = None
        self._df = None

    def _ai_detector(self):
        if self._ai is None:
            from .image_detector import AIImageDetector
            self._ai = AIImageDetector()
        return self._ai

    def _df_detector(self):
        if self._df is None:
            from .deepfake_detector import DeepfakeDetector
            self._df = DeepfakeDetector()
        return self._df

    def analyse(self, path, checks=("ai", "deepfake"), interval=1.0, max_frames=90,
                save_dir=None, batfd_csv=None, fps=25.0):
        ext = Path(path).suffix.lower()
        if ext not in IMAGE_EXT | VIDEO_EXT:
            raise ValueError("Supported: jpg, jpeg, png, mp4, avi, mov")
        video = ext in VIDEO_EXT
        report = {"file": str(path), "media_type": "video" if video else "image"}

        if "ai" in checks:
            try:
                det = self._ai_detector()
                if video:
                    from .video_detector import AIVideoDetector
                    report["ai_generated"] = AIVideoDetector(det).analyse(
                        path, interval, max_frames, save_dir)
                else:
                    report["ai_generated"] = det.analyse(path)
            except Exception as e:
                logging.exception("AI-generation screening failed")
                missing_module = getattr(e, "name", None)
                reason = (f"Missing Python module '{missing_module}'. Install project requirements."
                          if missing_module else
                          f"AI-generation model could not run ({type(e).__name__}). Check server logs.")
                report["ai_generated"] = {
                    "classification": "unavailable",
                    "reason": reason
                }
        if "deepfake" in checks:
            try:
                det = self._df_detector()
                report["deepfake"] = (det.analyse_video(path, interval, max_frames, save_dir)
                                      if video else det.analyse_image(path))
            except Exception as e:
                logging.exception("Face-manipulation screening failed")
                missing_module = getattr(e, "name", None)
                reason = (f"Missing Python module '{missing_module}'. Install project requirements."
                          if missing_module else
                          f"Face-manipulation model could not run ({type(e).__name__}). Check server logs.")
                report["deepfake"] = {
                    "classification": "unavailable",
                    "reason": reason
                }
        if batfd_csv and video:
            from .external import load_batfd_csv
            report["temporal_model_batfd"] = load_batfd_csv(batfd_csv, fps)
        report["summary"] = self._summary(report)
        return report

    @staticmethod
    def _summary(report):
        findings, labels = [], []
        names = {"ai_generated": "AI generation", "deepfake": "Face manipulation",
                 "temporal_model_batfd": "Temporal model (BA-TFD+)"}
        for key, name in names.items():
            r = report.get(key)
            if not r:
                continue
            c = r.get("classification", "unavailable")
            labels.append(c)
            segs = r.get("suspicious_segments") or []
            if c in FAKE:
                where = ("; suspicious at " + ", ".join(f"{s['start']}-{s['end']}" for s in segs)) if segs else ""
                scope = " (most of the video)" if r.get("scope") == "whole_video" else ""
                findings.append(f"{name}: {c.replace('_', ' ')}{scope}{where}")
            elif c == "inconclusive":
                findings.append(f"{name}: inconclusive, needs human review")
            elif c in REAL:
                findings.append(f"{name}: nothing detected")
            else:
                findings.append(f"{name}: {c} ({r.get('reason', '')})".strip())
        if any(c in FAKE for c in labels):
            status = "review_recommended"
        elif labels and all(c == "unavailable" for c in labels):
            status = "unavailable"
        elif any(c in ("inconclusive", "not_applicable", "unavailable") for c in labels):
            status = "inconclusive"
        elif labels and all(c in REAL for c in labels):
            status = "no_signals_detected"
        else:
            status = "unavailable"
        return {"status": status, "findings": findings,
                "caveat": ("Automated screening only. A flagged result may be a false positive, "
                           "and no detected signal does not prove that media is authentic. "
                           "Use human review and independent provenance evidence for important decisions.")}
