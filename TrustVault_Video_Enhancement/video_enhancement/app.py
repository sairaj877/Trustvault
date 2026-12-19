import json
import os
import re
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

import cv2
import core


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("TRUSTVAULT_DATA_DIR", PROJECT_ROOT / "data"))
MAX_UPLOAD_BYTES = 2 * 1024**3
JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
JOBS = {}
JOBS_LOCK = threading.Lock()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def storage_dirs():
    root = Path(DATA_ROOT)
    paths = {
        "root": root,
        "originals": root / "uploads" / "originals",
        "enhanced": root / "outputs" / "enhanced",
        "images": root / "outputs" / "images",
        "image_originals": root / "uploads" / "image_originals",
        "temporary": root / "temporary",
        "reports": root / "reports",
        "manifests": root / "manifests",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def manifest_path(job_id):
    return storage_dirs()["manifests"] / (job_id + ".json")


def read_manifest(job_id):
    path = manifest_path(job_id)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def get_job(job_id):
    if not JOB_ID_PATTERN.fullmatch(job_id):
        abort(404)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            return job
    manifest = read_manifest(job_id)
    if manifest is None:
        abort(404)
    paths = storage_dirs()
    complete = (
        (paths["enhanced"] / (job_id + "_enhanced.mp4")).is_file()
        and (paths["reports"] / (job_id + "_report.pdf")).is_file()
    )
    if not complete:
        return {
            "status": "failed",
            "progress": 0,
            "error": "The saved processing record is incomplete; verify its files.",
            "manifest": manifest,
        }
    return {"status": "done", "progress": 100, "manifest": manifest}


def public_status(job_id, job):
    result = {
        key: job[key]
        for key in ("status", "progress", "error", "manifest")
        if key in job
    }
    result["chain_ok"] = core.verify_chain(str(DATA_ROOT))
    result["files"] = {
        "original": "/file/{}/original".format(job_id),
        "enhanced": "/file/{}/enhanced".format(job_id),
        "manifest": "/file/{}/manifest".format(job_id),
        "report": "/file/{}/report".format(job_id),
    }
    return result


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(error="The upload exceeds the 2 GB limit."), 413


@app.get("/")
def home():
    return send_from_directory(str(PROJECT_ROOT), "index.html")


@app.get("/api/history")
def history():
    paths = storage_dirs()
    items = []
    for path in paths["manifests"].glob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as source:
                manifest = json.load(source)
        except (OSError, ValueError):
            continue
        job_id = manifest.get("job_id")
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            continue
        if not (paths["enhanced"] / (job_id + "_enhanced.mp4")).is_file():
            continue
        if not (paths["reports"] / (job_id + "_report.pdf")).is_file():
            continue
        items.append(
            {
                "job_id": job_id,
                "user": manifest.get("user", "unknown"),
                "original_file": manifest.get("original_file", "Original video"),
                "completed": manifest.get("completed"),
                "status": manifest.get("status", "completed"),
                "files": {
                    "enhanced": "/file/{}/enhanced".format(job_id),
                    "manifest": "/file/{}/manifest".format(job_id),
                    "report": "/file/{}/report".format(job_id),
                },
            }
        )
    items.sort(key=lambda item: item.get("completed") or "", reverse=True)
    return jsonify(items)


@app.post("/upload")
def upload():
    uploaded = request.files.get("video")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose a video file to upload."), 400
    original_name = secure_filename(uploaded.filename)
    extension = Path(original_name).suffix.lower()
    paths = storage_dirs()
    job_id = uuid.uuid4().hex
    stored_name = "{}_original{}".format(job_id, extension)
    source_path = paths["originals"] / stored_name
    uploaded.save(str(source_path))
    if not source_path.is_file() or source_path.stat().st_size == 0:
        source_path.unlink(missing_ok=True)
        return jsonify(error="The uploaded file is empty."), 400

    try:
        analysis = core.analyse(str(source_path))
        original_hash = core.sha256(str(source_path))
    except (ValueError, cv2.error) as error:
        source_path.unlink(missing_ok=True)
        return jsonify(error=str(error)), 400

    with JOBS_LOCK:
        JOBS[job_id] = {
            "src": str(source_path),
            "original_name": original_name,
            "stored_name": stored_name,
            "status": "ready",
            "progress": 0,
            "sha256": original_hash,
        }
    return jsonify(
        {
            "id": job_id,
            "file": "/file/{}/original".format(job_id),
            "sha256": original_hash,
            **analysis,
        }
    )


@app.post("/image/enhance")
def enhance_image():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose an image file to upload."), 400
    original_name = secure_filename(uploaded.filename)
    try:
        ops, parameters = core.validate_operations(
            request.form.getlist("ops"), {
                "gamma": {"gamma": request.form.get("gamma", 1.8)},
                "clahe": {"clip_limit": request.form.get("clahe", 2.0)},
                "sharpen": {"amount": request.form.get("sharpen", 0.5)},
            }
        )
    except ValueError as error:
        return jsonify(error=str(error)), 400
    if len(ops) == 0:
        return jsonify(error="Select at least one enhancement operation."), 400

    paths = storage_dirs()
    image_id = uuid.uuid4().hex
    extension = Path(original_name).suffix.lower() or ".img"
    source_path = paths["image_originals"] / (image_id + extension)
    output_path = paths["images"] / (image_id + "_enhanced.png")
    uploaded.save(str(source_path))
    if not source_path.is_file() or source_path.stat().st_size == 0:
        source_path.unlink(missing_ok=True)
        return jsonify(error="The uploaded image is empty."), 400
    try:
        with Image.open(str(source_path)) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated or multi-frame images are not supported; upload a still image.")
            image.verify()
        result = core.enhance_image(str(source_path), str(output_path), ops, parameters)
    except (
        ValueError, UnidentifiedImageError, Image.DecompressionBombError,
        OSError, cv2.error,
    ) as error:
        source_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        return jsonify(error=str(error) or "The uploaded file is not a readable image."), 400
    return jsonify(
        {
            **result,
            "id": image_id,
            "original_file": original_name,
            "original": "/image/{}/original".format(image_id),
            "enhanced": "/image/{}/enhanced".format(image_id),
        }
    )


@app.get("/image/<image_id>/<kind>")
def image_file(image_id, kind):
    if not JOB_ID_PATTERN.fullmatch(image_id) or kind not in {"original", "enhanced"}:
        abort(404)
    paths = storage_dirs()
    if kind == "original":
        matches = list(paths["image_originals"].glob(image_id + ".*"))
        if not matches:
            abort(404)
        return send_file(matches[0], as_attachment=False, conditional=True)
    output_path = paths["images"] / (image_id + "_enhanced.png")
    if not output_path.is_file():
        abort(404)
    return send_file(
        output_path,
        mimetype="image/png",
        as_attachment=True,
        download_name=image_id + "_enhanced.png",
        conditional=True,
    )


@app.post("/enhance/<job_id>")
def start_enhancement(job_id):
    job = get_job(job_id)
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Expected a JSON request body."), 400
    ops = body.get("ops")
    parameters = body.get("parameters", {})
    user = body.get("user", "unknown")
    if not isinstance(user, str) or len(user) > 120:
        return jsonify(error="Investigator ID must be 120 characters or fewer."), 400
    try:
        core.validate_operations(ops, parameters)
    except ValueError as error:
        return jsonify(error=str(error)), 400

    with JOBS_LOCK:
        if job["status"] != "ready":
            return jsonify(error="Upload a new video to start another enhancement."), 409
        job["status"] = "running"
        job["progress"] = 0

    def run():
        paths = storage_dirs()
        temp_dir = paths["temporary"] / job_id
        output_path = paths["enhanced"] / (job_id + "_enhanced.mp4")
        manifest_path_value = paths["manifests"] / (job_id + ".json")
        report_path = paths["reports"] / (job_id + "_report.pdf")
        try:
            manifest = core.enhance(
                job["src"],
                str(temp_dir),
                ops,
                str(paths["root"]),
                user.strip() or "unknown",
                lambda value: job.update(progress=value),
                parameters=parameters,
                output_path=str(output_path),
                manifest_path=str(manifest_path_value),
                job_id=job_id,
                original_name=job["original_name"],
            )
            core.create_pdf_report(manifest, str(report_path))
            job.update(status="done", progress=100, manifest=manifest)
        except Exception as error:
            if output_path.exists() and not manifest_path_value.exists():
                output_path.unlink()
            job.update(status="failed", error=str(error))
        finally:
            if temp_dir.exists():
                for temporary_file in temp_dir.iterdir():
                    if temporary_file.is_file():
                        temporary_file.unlink()
                try:
                    temp_dir.rmdir()
                except OSError:
                    pass

    threading.Thread(target=run, daemon=True).start()
    return jsonify(ok=True), 202


@app.get("/status/<job_id>")
def status(job_id):
    job = get_job(job_id)
    return jsonify(public_status(job_id, job))


@app.get("/file/<job_id>/<kind>")
def file(job_id, kind):
    job = get_job(job_id)
    paths = storage_dirs()
    manifest = job.get("manifest") or read_manifest(job_id)
    if kind == "original":
        if job.get("src"):
            source_path = Path(job["src"])
        elif manifest:
            stored_name = manifest.get("original_storage_file", "")
            if not stored_name or Path(stored_name).name != stored_name:
                abort(404)
            source_path = paths["originals"] / stored_name
        else:
            abort(404)
        if not source_path.is_file():
            abort(404)
        download_name = (
            manifest.get("original_file", "original video")
            if manifest
            else job.get("original_name", "original video")
        )
        return send_file(
            source_path,
            mimetype="video/mp4" if source_path.suffix.lower() == ".mp4" else None,
            as_attachment=False,
            download_name=download_name,
            conditional=True,
        )
    if kind == "enhanced":
        if not manifest:
            abort(404)
        output_path = paths["enhanced"] / (job_id + "_enhanced.mp4")
        if not output_path.is_file():
            abort(404)
        return send_file(
            output_path,
            mimetype="video/mp4",
            as_attachment=False,
            download_name=job_id + "_enhanced.mp4",
            conditional=True,
        )
    if kind == "manifest":
        path = manifest_path(job_id)
        if not path.is_file():
            abort(404)
        return send_file(
            path,
            mimetype="application/json",
            as_attachment=True,
            download_name=job_id + "_manifest.json",
        )
    if kind == "report":
        report_path = paths["reports"] / (job_id + "_report.pdf")
        if not report_path.is_file():
            abort(404)
        return send_file(
            report_path,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=job_id + "_report.pdf",
        )
    abort(404)


if __name__ == "__main__":
    storage_dirs()
    app.run(host="127.0.0.1", port=5000, threaded=True)
