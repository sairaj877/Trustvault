"""Video analysis, derivative generation, and tamper-evident audit records."""

import datetime as dt
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
from fractions import Fraction

import cv2
import numpy as np
from PIL import Image, ImageOps


LOCK = threading.Lock()
OPERATION_ORDER = ("denoise", "gamma", "retinex", "clahe", "sharpen", "upscale")
ALLOWED_OPS = set(OPERATION_ORDER)
PARAMETER_DEFAULTS = {
    "gamma": {"gamma": 1.8},
    "clahe": {"clip_limit": 2.0},
    "sharpen": {"amount": 0.5},
}
PARAMETER_LIMITS = {
    "gamma": {"gamma": (1.0, 2.6)},
    "clahe": {"clip_limit": (1.0, 4.0)},
    "sharpen": {"amount": (0.1, 1.0)},
}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def info(path):
    capture = cv2.VideoCapture(path)
    if capture.isOpened():
        ok, _ = capture.read()
        details = {
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        capture.release()
        if (
            ok and details["width"] > 0 and details["height"] > 0
            and details["frames"] > 0 and math.isfinite(details["fps"])
            and details["fps"] > 0
        ):
            details["duration_s"] = round(details["frames"] / details["fps"], 3)
            return details
    else:
        capture.release()

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("FFprobe is required to inspect uploaded videos.")
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
                "-show_entries", "format=duration",
                "-of", "json", path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        if not streams:
            raise ValueError("No video stream was found. Choose a readable video file.")
        stream = streams[0]
        fps = 0.0
        for rate in (stream.get("avg_frame_rate"), stream.get("r_frame_rate")):
            if not rate:
                continue
            try:
                fps = float(Fraction(rate))
            except (ValueError, ZeroDivisionError):
                continue
            if math.isfinite(fps) and fps > 0:
                break
        durations = (
            stream.get("duration"),
            data.get("format", {}).get("duration"),
        )
        duration = 0.0
        for duration_value in durations:
            if not duration_value or duration_value == "N/A":
                continue
            try:
                duration = float(duration_value)
            except ValueError:
                continue
            if math.isfinite(duration) and duration > 0:
                break
        frames_value = stream.get("nb_frames")
        frames = int(frames_value) if frames_value and frames_value != "N/A" else 0
        if not frames and duration > 0 and fps > 0:
            frames = max(1, round(duration * fps))
        details = {
            "width": int(stream.get("width", 0)),
            "height": int(stream.get("height", 0)),
            "fps": fps,
            "frames": frames,
            "duration_s": round(duration, 3),
        }
        if (
            details["width"] <= 0 or details["height"] <= 0
            or details["frames"] <= 0 or not math.isfinite(fps)
            or fps <= 0 or not math.isfinite(duration) or duration <= 0
        ):
            raise ValueError(
                "Video has no readable frames or valid duration. Try a video file "
                "supported by FFmpeg; still photos should use Image enhancement."
            )
        return details
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or "").strip()
        raise ValueError(
            "FFmpeg could not read this video. Check that the file is a supported "
            "video and is not damaged. {}".format(detail)
        )
    except (json.JSONDecodeError, ZeroDivisionError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith(
            ("No video stream", "Video has no readable")
        ):
            raise
        raise ValueError("Video metadata could not be read: {}".format(error))


def decoded_frames(path, frame_step=1):
    capture = cv2.VideoCapture(path)
    if capture.isOpened():
        ok, frame = capture.read()
        if ok:
            frame_index = 0
            try:
                while True:
                    if frame_index % frame_step == 0:
                        yield frame
                    frame_index += 1
                    if not capture.grab():
                        break
                    if frame_index % frame_step == 0:
                        ok, frame = capture.retrieve()
                        if not ok:
                            break
                    else:
                        frame = None
                return
            finally:
                capture.release()
        capture.release()
    else:
        capture.release()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to decode uploaded video frames.")
    metadata = info(path)
    width, height = metadata["width"], metadata["height"]
    frame_bytes = width * height * 3
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", path,
        "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt",
        "bgr24", "pipe:1",
    ]
    if frame_step > 1:
        command[command.index("-f"):command.index("-f")] = [
            "-vf", "select=not(mod(n\\,{}))".format(frame_step)
        ]
    with tempfile.TemporaryFile() as error_log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=error_log
        )
        try:
            while True:
                chunks = []
                remaining = frame_bytes
                while remaining:
                    chunk = process.stdout.read(min(remaining, 1 << 20))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                if not chunks:
                    break
                if remaining:
                    raise ValueError("FFmpeg returned an incomplete video frame.")
                yield np.frombuffer(b"".join(chunks), dtype=np.uint8).reshape(
                    (height, width, 3)
                )
            return_code = process.wait()
            error_log.seek(0)
            detail = error_log.read().decode("utf-8", "replace").strip()
            if return_code:
                raise ValueError(
                    "FFmpeg could not decode this video: {}".format(
                        detail or "unsupported or damaged video stream"
                    )
                )
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()


def metrics(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    noise = (
        np.abs(cv2.filter2D(gray.astype(float), -1, kernel)).mean()
        * np.sqrt(np.pi / 2)
        / 6
    )
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "noise": float(noise),
    }


def analyse(path, samples=30):
    meta = info(path)
    rows = []
    histogram = np.zeros(32, dtype=np.int64)
    step = max(1, meta["frames"] // max(1, samples))
    for frame in decoded_frames(path, step):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rows.append(metrics(frame))
        histogram += np.histogram(gray, bins=32, range=(0, 256))[0]
    if not rows:
        raise ValueError("No readable frames were found for analysis.")

    measured = {
        key: round(float(np.median([row[key] for row in rows])), 2)
        for key in ("brightness", "contrast", "sharpness", "noise")
    }
    issues, recommended = [], []
    if measured["brightness"] < 70:
        issues.append("Low average brightness")
        recommended.append("gamma")
    elif measured["brightness"] > 190:
        issues.append("High average brightness")
    if measured["contrast"] < 35:
        issues.append("Low global contrast")
        recommended.append("clahe")
    if measured["noise"] > 5:
        issues.append("Elevated estimated noise")
        recommended.insert(0, "denoise")
    if measured["sharpness"] < 100:
        issues.append("Low edge-energy measurement")
        recommended.append("sharpen")
    if meta["height"] < 480:
        issues.append("Low vertical resolution")
        recommended.append("upscale")

    histogram_total = int(histogram.sum()) or 1
    return {
        "meta": meta,
        "metrics": measured,
        "issues": issues,
        "recommended": list(dict.fromkeys(recommended)),
        "frames_counted": meta["frames"],
        "samples_counted": len(rows),
        "brightness_histogram": (histogram / histogram_total).round(5).tolist(),
        "measurement_note": (
            "Screening measurements only; no thresholds are calibrated for CCTV. "
            "Sharpness and brightness values do not establish evidential accuracy."
        ),
    }


def luminance_transform(frame, transform):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = transform(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def retinex(channel):
    values = channel.astype(np.float32) + 1
    result = np.log(values) - np.log(cv2.GaussianBlur(values, (0, 0), 30))
    return np.clip((result + 1) * 128, 0, 255).astype(np.uint8)


def validate_operations(ops, parameters):
    if not isinstance(ops, list) or not ops:
        raise ValueError("Select at least one enhancement operation.")
    if any(not isinstance(name, str) or name not in ALLOWED_OPS for name in ops):
        raise ValueError("One or more selected operations are not supported.")
    selected = [name for name in OPERATION_ORDER if name in ops]
    chosen_parameters = {}
    if parameters is not None and not isinstance(parameters, dict):
        raise ValueError("Operation parameters must be an object.")
    parameters = parameters or {}
    for name in selected:
        defaults = PARAMETER_DEFAULTS.get(name)
        if defaults is None:
            continue
        supplied = parameters.get(name, {})
        if not isinstance(supplied, dict):
            raise ValueError("Parameters for {} must be an object.".format(name))
        chosen_parameters[name] = dict(defaults)
        for key, value in supplied.items():
            if key not in PARAMETER_LIMITS[name]:
                raise ValueError("Unsupported {} parameter: {}".format(name, key))
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError("{} must be a number.".format(key))
            low, high = PARAMETER_LIMITS[name][key]
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError("{} must be between {} and {}.".format(key, low, high))
            chosen_parameters[name][key] = value
    return selected, chosen_parameters


def _apply(frame, name, parameters):
    if name == "denoise":
        return cv2.bilateralFilter(frame, 5, 35, 35)
    if name == "gamma":
        gamma = parameters["gamma"]
        lookup = (255 * (np.arange(256) / 255) ** (1 / gamma)).astype(np.uint8)
        return cv2.LUT(frame, lookup)
    if name == "retinex":
        return luminance_transform(frame, retinex)
    if name == "clahe":
        clip_limit = parameters["clip_limit"]
        clahe = cv2.createCLAHE(clip_limit, (8, 8))
        return luminance_transform(frame, clahe.apply)
    if name == "sharpen":
        amount = parameters["amount"]
        blurred = cv2.GaussianBlur(frame, (0, 0), 2)
        return cv2.addWeighted(frame, 1 + amount, blurred, -amount, 0)
    if name == "upscale":
        return cv2.resize(
            frame, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4
        )
    raise ValueError("Unsupported enhancement operation: {}".format(name))


def enhance_image(source_path, output_path, operations, parameters):
    with Image.open(source_path) as source:
        image = ImageOps.exif_transpose(source)
        if image.width * image.height > 100_000_000:
            raise ValueError("Images larger than 100 megapixels are not supported.")
        rgba = image.convert("RGBA")
        pixels = np.asarray(rgba)
    alpha = pixels[:, :, 3]
    frame = cv2.cvtColor(pixels[:, :, :3], cv2.COLOR_RGB2BGR)
    for name in operations:
        frame = _apply(frame, name, parameters.get(name, {}))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != alpha.shape:
        alpha = cv2.resize(alpha, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    output = Image.fromarray(np.dstack((rgb, alpha)), "RGBA")
    output.save(output_path, format="PNG", optimize=False)
    return {
        "width": output.width,
        "height": output.height,
        "original_sha256": sha256(source_path),
        "enhanced_sha256": sha256(output_path),
        "operations": operations,
    }


def _probe_video(path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("FFprobe is required to validate the generated MP4.")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            path,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    if not streams or streams[0].get("codec_name") != "h264":
        raise RuntimeError("Generated video did not validate as H.264.")
    if int(data.get("format", {}).get("size", 0)) <= 0:
        raise RuntimeError("Generated MP4 is empty.")
    duration = float(data.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("Generated MP4 has invalid duration.")
    return streams[0]


def _paired_metrics(source_path, enhanced_path, target_size):
    rows = []
    source_frames = iter(decoded_frames(source_path, frame_step=10))
    enhanced_frames = iter(decoded_frames(enhanced_path, frame_step=10))
    while True:
        try:
            source_frame = next(source_frames)
            enhanced_frame = next(enhanced_frames)
        except StopIteration:
            break
        comparable = cv2.resize(
            enhanced_frame, target_size, interpolation=cv2.INTER_AREA
        )
        rows.append((metrics(source_frame), metrics(comparable)))
    if not rows:
        raise RuntimeError("Could not compare frames from the generated video.")
    return {
        key: {
            side: round(float(np.mean([row[position][key] for row in rows])), 2)
            for position, side in ((0, "before"), (1, "after"))
        }
        for key in ("brightness", "contrast", "sharpness", "noise")
    }


def db(root):
    os.makedirs(root, exist_ok=True)
    connection = sqlite3.connect(os.path.join(root, "audit.db"))
    connection.execute(
        "CREATE TABLE IF NOT EXISTS log("
        "seq INTEGER PRIMARY KEY, time TEXT, record TEXT, prev TEXT, hash TEXT)"
    )
    for operation in ("UPDATE", "DELETE"):
        connection.execute(
            "CREATE TRIGGER IF NOT EXISTS no_{} BEFORE {} ON log "
            "BEGIN SELECT RAISE(ABORT,'append only'); END".format(
                operation.lower(), operation
            )
        )
    connection.commit()
    return connection


def link(seq, timestamp, record, previous_hash):
    return hashlib.sha256(
        json.dumps(
            [seq, timestamp, record, previous_hash], sort_keys=True
        ).encode("utf-8")
    ).hexdigest()


def audit(root, record):
    with LOCK:
        connection = db(root)
        try:
            with connection:
                previous = connection.execute(
                    "SELECT seq, hash FROM log ORDER BY seq DESC LIMIT 1"
                ).fetchone() or (0, "0" * 64)
                sequence = previous[0] + 1
                timestamp = now()
                serialized = json.dumps(record, sort_keys=True)
                digest = link(sequence, timestamp, serialized, previous[1])
                connection.execute(
                    "INSERT INTO log VALUES(?,?,?,?,?)",
                    (sequence, timestamp, serialized, previous[1], digest),
                )
            return digest
        finally:
            connection.close()


def verify_chain(root):
    connection = db(root)
    previous = "0" * 64
    try:
        records = connection.execute(
            "SELECT seq, time, record, prev, hash FROM log ORDER BY seq"
        )
        for expected, (sequence, timestamp, record, prior, digest) in enumerate(
            records, 1
        ):
            if (
                sequence != expected
                or prior != previous
                or digest != link(sequence, timestamp, record, prior)
            ):
                return False
            previous = digest
        return True
    finally:
        connection.close()


def enhance(
    src,
    temp_dir,
    ops,
    audit_root,
    user="unknown",
    progress=lambda value: None,
    parameters=None,
    output_path=None,
    manifest_path=None,
    job_id=None,
    original_name=None,
):
    chosen, operation_parameters = validate_operations(ops, parameters)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is required for validated browser-compatible H.264 output. "
            "Add ffmpeg.exe to PATH and restart the app."
        )
    if not shutil.which("ffprobe"):
        raise RuntimeError("FFprobe was not found beside FFmpeg; install a full FFmpeg build.")

    os.makedirs(temp_dir, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(temp_dir, "enhanced.mp4")
    if manifest_path is None:
        manifest_path = os.path.join(temp_dir, "manifest.json")

    before_hash = sha256(src)
    started = now()
    source_meta = info(src)
    processed_frames = 0
    encoder = None
    encoder_error = None
    frame_width = None
    frame_height = None
    fps = source_meta["fps"]
    for frame in decoded_frames(src):
        result = frame
        for name in chosen:
            result = _apply(result, name, operation_parameters.get(name, {}))
        if encoder is None:
            frame_height, frame_width = result.shape[:2]
            if frame_width % 2:
                frame_width += 1
            if frame_height % 2:
                frame_height += 1
            command = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "{}x{}".format(frame_width, frame_height),
                "-r",
                "{:.6f}".format(fps),
                "-i",
                "pipe:0",
                "-i",
                src,
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-profile:v",
                "high",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                output_path,
            ]
            encoder = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=False,
            )
        if frame_width != result.shape[1] or frame_height != result.shape[0]:
            result = cv2.copyMakeBorder(
                result,
                0,
                frame_height - result.shape[0],
                0,
                frame_width - result.shape[1],
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        try:
            encoder.stdin.write(result.tobytes())
        except (BrokenPipeError, OSError) as error:
            encoder_error = error
            break
        processed_frames += 1
        progress(min(95, int(95 * processed_frames / source_meta["frames"])))
    if encoder is not None:
        encoder.stdin.close()
        return_code = encoder.wait()
        if return_code != 0:
            encoder_error = (encoder.stderr.read() or b"").decode("utf-8", "replace").strip()
        else:
            encoder_error = None

    if processed_frames == 0:
        raise RuntimeError("Enhancement produced no video frames.")
    if encoder_error:
        raise RuntimeError("FFmpeg could not encode the derivative: {}".format(encoder_error))
    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("The temporary video file is empty.")

    probe = _probe_video(output_path)
    output_meta = info(output_path)
    if output_meta["frames"] != processed_frames:
        raise RuntimeError(
            "Generated MP4 frame count mismatch (expected {}, got {}).".format(
                processed_frames, output_meta["frames"]
            )
        )
    if abs(output_meta["fps"] - source_meta["fps"]) > max(0.01, source_meta["fps"] * 0.001):
        raise RuntimeError("Generated MP4 frame rate differs from the source.")
    if not os.path.getsize(output_path):
        raise RuntimeError("Generated MP4 is empty.")
    if sha256(src) != before_hash:
        raise RuntimeError("Original evidence hash changed during processing.")

    paired = _paired_metrics(
        src, output_path, (source_meta["width"], source_meta["height"])
    )
    operation_records = []
    names = {
        "denoise": "OpenCV bilateral filter (fast edge-aware)",
        "gamma": "Gamma correction",
        "retinex": "Single-scale Retinex on luminance",
        "clahe": "CLAHE on luminance",
        "sharpen": "Unsharp mask",
        "upscale": "Lanczos interpolation (not AI super-resolution)",
    }
    defaults = {
        "denoise": {"diameter": 5, "sigma_color": 35, "sigma_space": 35},
        "gamma": {"gamma": 1.8},
        "retinex": {"sigma": 30},
        "clahe": {"clip_limit": 2.0, "grid": 8},
        "sharpen": {"amount": 0.5, "sigma": 2},
        "upscale": {"scale": 2},
    }
    for name in chosen:
        operation_records.append(
            {
                "name": name,
                "algorithm": names[name],
                "parameters": operation_parameters.get(name, defaults[name]),
            }
        )

    manifest = {
        "job_id": job_id,
        "user": user or "unknown",
        "original_file": original_name or os.path.basename(src),
        "original_storage_file": os.path.basename(src),
        "original_sha256": before_hash,
        "enhanced_file": os.path.basename(output_path),
        "report_file": "{}_report.pdf".format(job_id or "report"),
        "enhanced_sha256": sha256(output_path),
        "operations": operation_records,
        "software": {
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "codec": probe["codec_name"],
        },
        "started": started,
        "completed": now(),
        "frames_processed": processed_frames,
        "source": source_meta,
        "output": output_meta,
        "before": {key: values["before"] for key, values in paired.items()},
        "after": {key: values["after"] for key, values in paired.items()},
        "status": "completed",
        "preservation_verified": True,
        "warnings": [
            "Enhanced output is a derivative. Preserve and assess the original separately.",
            "Enhancement can introduce artifacts; metric changes do not establish authenticity.",
            "Source audio is copied when present; variable-frame-rate timing is normalized.",
            "Lanczos upscaling interpolates pixels and does not recover real detail.",
        ],
    }
    manifest["audit_hash"] = audit(audit_root, manifest)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as destination:
        json.dump(manifest, destination, indent=2)
    progress(100)
    return manifest


def create_pdf_report(manifest, output_path):
    from html import escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle(
        "TrustVaultCell",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9,
        spaceAfter=0,
    )
    document = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="TrustVault Forensic Processing Report",
        author="TrustVault",
    )
    story = [
        Paragraph("TrustVault | Forensic Processing Report", styles["Title"]),
        Paragraph(
            "Derivative processing record. This report does not establish authenticity.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]

    def add_table(title, rows):
        story.append(Paragraph(title, styles["Heading2"]))
        if len(rows[0]) == 3:
            widths = [1.6 * inch, 2.5 * inch, 2.5 * inch]
        else:
            widths = [1.8 * inch, 5.2 * inch]
        wrapped = [
            [
                Paragraph(escape(str(value)), cell_style)
                for value in row
            ]
            for row in rows
        ]
        table = Table(wrapped, colWidths=widths, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183248")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CAD5DE")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("WORDWRAP", (0, 0), (-1, -1), "CJK"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend((table, Spacer(1, 10)))

    source = manifest["source"]
    output = manifest["output"]
    add_table(
        "Case and preservation",
        [
            ["Field", "Value"],
            ["Job ID", str(manifest.get("job_id", ""))],
            ["Investigator", str(manifest.get("user", "unknown"))],
            ["Started / completed", "{} / {}".format(manifest["started"], manifest["completed"])],
            ["Original SHA-256", manifest["original_sha256"]],
            ["Enhanced SHA-256", manifest["enhanced_sha256"]],
            ["Original unchanged", str(manifest.get("preservation_verified", False))],
            ["Audit-chain hash", manifest.get("audit_hash", "")],
        ],
    )
    add_table(
        "Video information",
        [
            ["Field", "Original / Enhanced"],
            [
                "Resolution",
                "{}x{} / {}x{}".format(
                    source["width"], source["height"], output["width"], output["height"]
                ),
            ],
            ["Frame rate", "{:.3f} / {:.3f} fps".format(source["fps"], output["fps"])],
            ["Duration", "{:.3f} / {:.3f} s".format(source["duration_s"], output["duration_s"])],
            ["Frames processed", str(manifest["frames_processed"])],
        ],
    )
    metric_rows = [["Measurement", "Original", "Enhanced"]]
    for key in ("brightness", "contrast", "sharpness", "noise"):
        metric_rows.append([key.title(), str(manifest["before"][key]), str(manifest["after"][key])])
    add_table("Paired frame measurements", metric_rows)
    operation_rows = [["Operation", "Algorithm and parameters"]]
    for operation in manifest["operations"]:
        operation_rows.append(
            [
                operation["name"],
                "{}; {}".format(operation["algorithm"], json.dumps(operation["parameters"])),
            ]
        )
    add_table("Selected operations", operation_rows)
    story.append(Paragraph("Warnings", styles["Heading2"]))
    for warning in manifest["warnings"]:
        story.append(Paragraph("- {}".format(escape(warning)), styles["BodyText"]))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Local hash chains are tamper-evident only within the limits of this machine; "
            "they are not an independent proof of authenticity.",
            styles["Italic"],
        )
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    document.build(story)
