"""Video metadata extraction using FFprobe with an OpenCV fallback."""

import json
import os
import shutil
import subprocess
from datetime import datetime
from fractions import Fraction

import cv2

from video_analysis.timestamp_sources import describe_timestamp


KNOWN_FFPROBE_PATH = (
    "C:\\Users\\SAIRAJ\\AppData\\Local\\Microsoft\\WinGet\\Packages\\"
    "Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe\\"
    "ffmpeg-9.1-full_build-shared\\bin\\ffprobe.exe"
)


def find_ffprobe_executable(configured_path=None):
    """Resolve configured, environment, PATH, then known installation paths."""
    candidates = [configured_path, os.environ.get("TRUSTVAULT_FFPROBE"), shutil.which("ffprobe"), KNOWN_FFPROBE_PATH]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def _fraction(value):
    try:
        parsed = Fraction(str(value))
        return float(parsed) if parsed.denominator else None
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def _run_ffprobe(path, executable, timeout=30):
    if executable is None:
        return None, "FFprobe executable was not found (configured path, PATH, and known location checked)."
    command = [executable, "-v", "error", "-show_format", "-show_streams", "-of", "json", path]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, "FFprobe could not run: {}".format(error)
    if completed.returncode != 0:
        return None, "FFprobe returned {}: {}".format(completed.returncode, completed.stderr.strip())
    try:
        data = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as error:
        return None, "FFprobe returned invalid JSON: {}".format(error)
    if not isinstance(data, dict):
        return None, "FFprobe JSON root was not an object."
    return data, None


def _extract_ffprobe(data):
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    streams = data.get("streams") if isinstance(data.get("streams"), list) else []
    video = next((stream for stream in streams if isinstance(stream, dict) and stream.get("codec_type") == "video"), {})
    avg_rate = video.get("avg_frame_rate")
    real_rate = video.get("r_frame_rate")
    values = {
        "format_name": fmt.get("format_name"),
        "duration_seconds": _number(fmt.get("duration")),
        "file_size_bytes": _integer(fmt.get("size")),
        "format_start_time": _number(fmt.get("start_time")),
        "format_tags": fmt.get("tags", {}),
        "codec": video.get("codec_name"),
        "codec_long_name": video.get("codec_long_name"),
        "width": _integer(video.get("width")),
        "height": _integer(video.get("height")),
        "fps": _fraction(avg_rate) or _fraction(real_rate),
        "avg_frame_rate_raw": avg_rate,
        "r_frame_rate_raw": real_rate,
        "frame_count": _integer(video.get("nb_frames")),
        "stream_start_time": _number(video.get("start_time")),
        "time_base": video.get("time_base"),
        "stream_tags": video.get("tags", {}),
        "streams": streams,
    }
    values["resolution"] = "{} x {}".format(values["width"], values["height"]) if values["width"] and values["height"] else None
    values["creation_time_candidates"] = []
    for scope, tags in (("format", values["format_tags"]), ("video_stream", values["stream_tags"])):
        if isinstance(tags, dict):
            for key, value in tags.items():
                if key.lower() == "creation_time":
                    values["creation_time_candidates"].append({
                        "scope": scope, "key": key,
                        "timestamp": describe_timestamp(value, "embedded_metadata"),
                    })
    return values


def _number(value):
    try:
        number = float(value)
        return number if number >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _integer(value):
    try:
        result = int(value)
        return result if result >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _opencv_metadata(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return {}, "OpenCV could not open the video."
    try:
        width = _integer(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = _integer(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = _number(cap.get(cv2.CAP_PROP_FPS))
        count = _integer(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4)).strip()
        return {
            "width": width, "height": height,
            "resolution": "{} x {}".format(width, height) if width and height else None,
            "fps": fps, "frame_count": count,
            "duration_seconds": count / fps if count is not None and fps else None,
            "codec": codec or None,
        }, None
    finally:
        cap.release()


def analyze_video_metadata(file_path, ffprobe_path=None, timeout=30):
    """Extract available metadata; provenance and timestamp uncertainty are retained."""
    if not os.path.exists(file_path):
        return {"status": "ERROR", "message": "Video file not found."}

    ffprobe_path = find_ffprobe_executable(ffprobe_path)
    probed, probe_error = _run_ffprobe(file_path, ffprobe_path, timeout)
    data = _extract_ffprobe(probed) if probed is not None else {}
    fallback, fallback_error = _opencv_metadata(file_path)
    conflicts = []
    sources = {}
    for key, value in fallback.items():
        if data.get(key) is None and value is not None:
            data[key] = value
            sources[key] = "opencv"
        elif value is not None and data.get(key) is not None:
            left, right = data[key], value
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                differs = abs(left - right) > max(0.05, abs(left) * 0.01)
            else:
                differs = str(left).lower() != str(right).lower()
            if differs:
                conflicts.append({"field": key, "ffprobe": left, "opencv": right})
        if data.get(key) is not None:
            sources.setdefault(key, "ffprobe" if probed is not None and key in _extract_ffprobe(probed) else "opencv")

    try:
        stat = os.stat(file_path)
        actual_size = stat.st_size
    except OSError:
        stat = None
        actual_size = os.path.getsize(file_path)
    if data.get("file_size_bytes") is not None and data["file_size_bytes"] != actual_size:
        conflicts.append({"field": "file_size_bytes", "ffprobe": data["file_size_bytes"], "filesystem": actual_size})
    data["file_size_bytes"] = actual_size
    sources["file_size_bytes"] = "filesystem_stat"
    data["filesystem_timestamps"] = ({
        "created": describe_timestamp(datetime.fromtimestamp(stat.st_ctime).astimezone().isoformat(), "filesystem_creation"),
        "modified": describe_timestamp(datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(), "filesystem_modification"),
    } if stat is not None else {"created": None, "modified": None})
    for key in ("format_name", "format_start_time", "avg_frame_rate_raw", "r_frame_rate_raw", "time_base", "format_tags", "stream_tags", "streams", "creation_time_candidates", "codec_long_name"):
        if key in data and key not in sources:
            sources[key] = "ffprobe" if probed is not None else "unknown"
    for key in ("width", "height", "resolution", "fps", "frame_count", "duration_seconds", "codec"):
        if data.get(key) is not None:
            sources.setdefault(key, "ffprobe" if probed is not None else "opencv")
    data.update({
        "status": "SUCCESS" if any(data.get(key) is not None for key in ("width", "height", "duration_seconds", "codec")) else "PARTIAL",
        "filename": os.path.basename(file_path),
        "metadata_sources": sources,
        "metadata_conflicts": conflicts,
        "ffprobe_executable": ffprobe_path,
        "ffprobe_error": probe_error,
        "opencv_error": fallback_error,
        "message": None,
    })
    if data.get("fps") is not None:
        data["fps"] = round(data["fps"], 6)
    return data


if __name__ == "__main__":
    test_video = input("Enter video file path: ").strip().strip('"')
    print(json.dumps(analyze_video_metadata(test_video), indent=2, default=str))
