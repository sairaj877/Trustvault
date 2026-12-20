"""Authenticated Flask routes for queued video-analysis jobs."""

import json
import math
import os
import re
import secrets
from pathlib import Path

from flask import Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, send_file, url_for

from database import analysis_jobs
from video_analysis.service import AnalysisService, OPERATION_SPECS
from video_analysis.worker_launcher import launch_job


analysis_blueprint = Blueprint("analysis", __name__, url_prefix="/analysis")
JOB_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,128}\Z")
FORM_FIELDS = {"csrf_token", "evidence_id", "operation", "timeout_seconds",
               "interval_seconds", "submission_id"}


def _is_link_or_junction(path):
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction and is_junction())


def _paths():
    return {
        "db_path": current_app.config.get("ANALYSIS_DB_PATH", analysis_jobs.DEFAULT_DB_PATH),
        "evidence_root": current_app.config.get("ANALYSIS_EVIDENCE_ROOT", analysis_jobs.DEFAULT_EVIDENCE_ROOT),
        "output_root": current_app.config.get("ANALYSIS_OUTPUT_ROOT", analysis_jobs.DEFAULT_OUTPUT_ROOT),
    }


def _service():
    return AnalysisService(
        **_paths(), software_version=current_app.config.get("TRUSTVAULT_VERSION", "unversioned")
    )


def _public_job(row):
    keys = ("job_id", "evidence_id", "input_sha256", "operation", "status", "created_at",
            "started_at", "completed_at", "error_code", "error_message")
    return {key: row.get(key) for key in keys}


def _manifest_for_job(row):
    output_root = Path(_paths()["output_root"]).resolve()
    if not JOB_ID_PATTERN.fullmatch(row.get("job_id", "")):
        abort(404)
    expected_dir = output_root / row["job_id"]
    raw_output_dir = Path(row.get("output_directory", ""))
    raw_manifest_path = Path(row.get("manifest_path", ""))
    if _is_link_or_junction(raw_output_dir) or _is_link_or_junction(raw_manifest_path):
        abort(404)
    output_dir = raw_output_dir.resolve()
    manifest_path = raw_manifest_path.resolve()
    try:
        if os.path.commonpath((str(output_root), str(output_dir))) != str(output_root):
            abort(404)
        if output_dir != expected_dir or manifest_path.parent != output_dir:
            abort(404)
    except ValueError:
        abort(404)
    if output_dir.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
        abort(404)
    try:
        if manifest_path.stat().st_size > 2 * 1024 * 1024:
            abort(404)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        abort(404)
    if not isinstance(manifest, dict) or manifest.get("job_id") != row["job_id"]:
        abort(404)
    return output_dir, manifest


def _worker_launch(row):
    result = launch_job(row["job_id"], **_paths())
    if result["ok"]:
        flash("Worker accepted the queued job (process {}).".format(result["pid"]), "success")
    elif result.get("code") == "WORKER_BUSY":
        flash("The job is queued. Another job is currently running; use Start queued job from this page after it finishes.", "warning")
    else:
        current_app.logger.warning("Analysis worker launch failed: %s", result.get("code", "unknown"))
        flash("The job remains queued, but the worker could not be started. Use Start queued job to retry.", "error")
    return result


@analysis_blueprint.route("/", methods=["GET"])
def dashboard():
    try:
        records = current_app.config.get("EVIDENCE_RECORDS_PROVIDER")
        if records:
            evidence = records()
        else:
            from database.database import get_connection
            connection = get_connection() if str(_paths()["db_path"]) == str(analysis_jobs.DEFAULT_DB_PATH) else None
            if connection is None:
                import sqlite3
                connection = sqlite3.connect(str(_paths()["db_path"]))
            try:
                evidence = connection.execute(
                    "SELECT id, filename, sha256_hash, registered_at FROM evidence ORDER BY id DESC LIMIT 250"
                ).fetchall()
            finally:
                connection.close()
        jobs = analysis_jobs.list_analysis_jobs(db_path=_paths()["db_path"], limit=100)
    except Exception:
        current_app.logger.exception("Could not load the analysis dashboard")
        return render_template("analysis_dashboard.html", evidence=[], jobs=[],
                               operations=OPERATION_SPECS, error="Analysis records are temporarily unavailable."), 503
    return render_template("analysis_dashboard.html", evidence=evidence, jobs=jobs,
                           operations=OPERATION_SPECS, submission_id=secrets.token_hex(16), error=None)


@analysis_blueprint.route("/jobs", methods=["POST"])
def submit_job():
    unexpected = set(request.form.keys()) - FORM_FIELDS
    if unexpected:
        flash("The submitted analysis form contains unsupported fields.", "error")
        return redirect(url_for("analysis.dashboard")), 400
    try:
        evidence_id = int(request.form.get("evidence_id", ""))
        if evidence_id <= 0:
            raise ValueError
    except (TypeError, ValueError):
        flash("Choose a valid registered evidence record.", "error")
        return redirect(url_for("analysis.dashboard")), 400
    operation = request.form.get("operation", "")
    submission_id = request.form.get("submission_id", "")
    if not JOB_ID_PATTERN.fullmatch(submission_id):
        flash("The submission token is invalid. Reload the analysis page and try again.", "error")
        return redirect(url_for("analysis.dashboard")), 400

    configuration = {}
    try:
        if operation == "metadata" and request.form.get("timeout_seconds", ""):
            if request.form.get("interval_seconds", ""):
                raise ValueError
            configuration["timeout_seconds"] = int(request.form["timeout_seconds"])
        elif operation == "frame_summary" and request.form.get("interval_seconds", ""):
            if request.form.get("timeout_seconds", ""):
                raise ValueError
            value = float(request.form["interval_seconds"])
            if not math.isfinite(value):
                raise ValueError
            configuration["interval_seconds"] = value
        elif operation == "metadata" and request.form.get("interval_seconds", ""):
            raise ValueError
        elif operation == "frame_summary" and request.form.get("timeout_seconds", ""):
            raise ValueError
        elif operation not in {"metadata", "frame_summary", "regional_sequence"}:
            raise ValueError
    except (TypeError, ValueError):
        flash("The operation settings are invalid.", "error")
        return redirect(url_for("analysis.dashboard")), 400

    try:
        result = _service().prepare_job(evidence_id, operation, configuration, job_id=submission_id)
    except (OSError, ValueError):
        current_app.logger.exception("Analysis service configuration or preparation failed")
        flash("Analysis is temporarily unavailable because its configured storage could not be used.", "error")
        return redirect(url_for("analysis.dashboard")), 503
    if not result["ok"]:
        if result["error"]["code"] == "DUPLICATE_JOB_ID":
            row = analysis_jobs.get_analysis_job(submission_id, db_path=_paths()["db_path"])
            if row:
                output_dir, manifest = _manifest_for_job(row)
                normalized_configuration = AnalysisService._validate_configuration(operation, configuration)
                if (row["evidence_id"] == evidence_id and manifest.get("operation") == operation
                        and manifest.get("configuration") == normalized_configuration):
                    if row["status"] == "QUEUED":
                        _worker_launch(row)
                    return redirect(url_for("analysis.job_detail", job_id=submission_id))
        message = "Regional sequence analysis is not available yet." if result["error"]["code"] == "OPERATION_UNAVAILABLE" else "The analysis job could not be queued: {}.".format(result["error"]["message"])
        flash(message, "error")
        return redirect(url_for("analysis.dashboard")), 400

    row = analysis_jobs.get_analysis_job(submission_id, db_path=_paths()["db_path"])
    if row is None:
        current_app.logger.error("Prepared analysis job was not readable after creation")
        flash("The analysis job was created but could not be loaded.", "error")
        return redirect(url_for("analysis.dashboard")), 503
    _worker_launch(row)
    return redirect(url_for("analysis.job_detail", job_id=submission_id), code=303)


@analysis_blueprint.route("/jobs/<job_id>", methods=["GET"])
def job_detail(job_id):
    if not JOB_ID_PATTERN.fullmatch(job_id):
        abort(404)
    try:
        row = analysis_jobs.get_analysis_job(job_id, db_path=_paths()["db_path"])
    except analysis_jobs.AnalysisJobError:
        abort(503)
    if row is None:
        abort(404)
    _, manifest = _manifest_for_job(row)
    display_job = _public_job(row)
    display_job["registered_filename"] = manifest.get("registered_filename", "Unavailable")
    return render_template("analysis_job.html", job=display_job,
                           artifacts=manifest.get("output_artifacts", []) if row["status"] == "COMPLETED" else [])


@analysis_blueprint.route("/jobs/<job_id>/status", methods=["GET"])
def job_status(job_id):
    if not JOB_ID_PATTERN.fullmatch(job_id):
        abort(404)
    try:
        row = analysis_jobs.get_analysis_job(job_id, db_path=_paths()["db_path"])
    except analysis_jobs.AnalysisJobError:
        abort(503)
    if row is None:
        abort(404)
    return jsonify(_public_job(row))


@analysis_blueprint.route("/jobs/<job_id>/start", methods=["POST"])
def start_queued_job(job_id):
    if not JOB_ID_PATTERN.fullmatch(job_id):
        abort(404)
    try:
        row = analysis_jobs.get_analysis_job(job_id, db_path=_paths()["db_path"])
    except analysis_jobs.AnalysisJobError:
        abort(503)
    if row is None:
        abort(404)
    if row["status"] != "QUEUED":
        flash("Only queued jobs can be started.", "error")
        return redirect(url_for("analysis.job_detail", job_id=job_id)), 409
    _worker_launch(row)
    return redirect(url_for("analysis.job_detail", job_id=job_id), code=303)


@analysis_blueprint.route("/jobs/<job_id>/artifacts/<path:artifact_name>", methods=["GET"])
def download_artifact(job_id, artifact_name):
    if not JOB_ID_PATTERN.fullmatch(job_id):
        abort(404)
    try:
        row = analysis_jobs.get_analysis_job(job_id, db_path=_paths()["db_path"])
    except analysis_jobs.AnalysisJobError:
        abort(503)
    if row is None or row["status"] != "COMPLETED":
        abort(404)
    output_dir, manifest = _manifest_for_job(row)
    artifacts = manifest.get("output_artifacts")
    if not isinstance(artifacts, list) or artifact_name not in artifacts:
        abort(404)
    permitted_names = {
        "metadata": {"metadata.json"},
        "frame_summary": {"frame_summary.json"},
    }
    if artifact_name not in permitted_names.get(row["operation"], set()):
        abort(404)
    candidate = (output_dir / artifact_name).resolve()
    try:
        if os.path.commonpath((str(output_dir), str(candidate))) != str(output_dir):
            abort(404)
    except ValueError:
        abort(404)
    if candidate == output_dir or not candidate.is_file():
        abort(404)
    relative = Path(artifact_name)
    current = output_dir
    for part in relative.parts:
        if part in {".", ".."}:
            abort(404)
        current = current / part
        if _is_link_or_junction(current):
            abort(404)
    return send_file(candidate, as_attachment=True, download_name=candidate.name,
                     conditional=True, max_age=0)
