"""Bounded, isolated execution for validated analysis jobs.

Run this module from a dedicated worker process. It has no Flask dependency and
accepts only database job IDs. Analysis functions run in a spawned child process
so the parent can enforce a wall-clock deadline and terminate overdue work.
"""

import json
import math
import multiprocessing
import os
import re
import threading
from pathlib import Path

from filelock import FileLock, Timeout

from database import analysis_jobs as job_store
from video_analysis.service import AnalysisService


MAX_CONCURRENT_JOBS = 1
MAX_EXECUTION_SECONDS = 120
MAX_INPUT_BYTES = 512 * 1024 * 1024
MAX_FRAME_SUMMARY_SAMPLES = 120
MAX_OUTPUT_BYTES = 10 * 1024 * 1024
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
JOB_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,128}\Z")


def _is_link_or_junction(path):
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction and is_junction())


def estimate_frame_samples(duration_seconds, interval_seconds):
    """Conservative sample count for the existing zero-to-duration loop."""
    if (not math.isfinite(duration_seconds) or duration_seconds <= 0
            or not math.isfinite(interval_seconds) or interval_seconds <= 0):
        raise ValueError("Video duration and sample interval must be finite and positive.")
    return math.ceil(duration_seconds / interval_seconds)


def _child_execute(operation, input_path, configuration, output_directory,
                   timeout_seconds, max_frame_samples, max_output_bytes, result_queue):
    """Hard-coded child dispatch; job data cannot name Python code or commands."""
    try:
        if operation == "metadata":
            from video_analysis.metadata_analyzer import analyze_video_metadata
            result = analyze_video_metadata(input_path, timeout=configuration["timeout_seconds"])
            if not isinstance(result, dict) or result.get("status") == "ERROR":
                raise RuntimeError("Metadata analysis returned no usable result.")
            artifact_name = "metadata.json"
        elif operation == "frame_summary":
            from video_analysis.frame_analyzer import analyze_video_frames
            import cv2
            capture = cv2.VideoCapture(input_path)
            try:
                if not capture.isOpened():
                    raise RuntimeError("Could not open the registered video for frame analysis.")
                fps = capture.get(cv2.CAP_PROP_FPS)
                total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                if not math.isfinite(fps) or fps <= 0 or not math.isfinite(total_frames) or total_frames <= 0:
                    raise RuntimeError("Video duration could not be validated before frame sampling.")
                duration = total_frames / fps
                interval = configuration["interval_seconds"]
                estimated_samples = estimate_frame_samples(duration, interval)
                if estimated_samples > max_frame_samples:
                    result_queue.put({"ok": False, "code": "FRAME_SAMPLE_LIMIT_EXCEEDED",
                                      "message": "The requested interval would exceed the worker frame-sample limit."})
                    return
            finally:
                capture.release()
            result = analyze_video_frames(input_path, interval_seconds=configuration["interval_seconds"])
            if not isinstance(result, dict) or result.get("status") != "SUCCESS":
                raise RuntimeError("Frame analysis did not complete successfully.")
            if len(result.get("frame_details", [])) > max_frame_samples:
                raise RuntimeError("Frame analysis exceeded the worker frame-sample limit.")
            artifact_name = "frame_summary.json"
        else:
            result_queue.put({"ok": False, "code": "OPERATION_UNAVAILABLE",
                              "message": "This operation has no safe callable worker implementation."})
            return

        payload = json.dumps({"operation": operation, "result": result},
                             indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
        if len(payload) > max_output_bytes:
            result_queue.put({"ok": False, "code": "OUTPUT_SIZE_LIMIT_EXCEEDED",
                              "message": "The analysis result exceeds the worker output-size limit."})
            return
        artifact_path = Path(output_directory) / artifact_name
        with artifact_path.open("xb") as stream:
            stream.write(payload)
            stream.write(b"\n")
        result_queue.put({"ok": True, "artifacts": [artifact_name]})
    except BaseException as error:
        result_queue.put({"ok": False, "code": "ANALYSIS_FAILED",
                          "message": f"Analysis failed ({type(error).__name__})."})


def _run_isolated_operation(operation, input_path, configuration, output_directory,
                            timeout_seconds, max_frame_samples, max_output_bytes):
    """Run fixed operation dispatch in a child and terminate it on deadline."""
    return _run_isolated_target(
        _child_execute,
        (operation, str(input_path), configuration, str(output_directory),
         timeout_seconds, max_frame_samples, max_output_bytes),
        timeout_seconds,
    )


def _run_isolated_target(target, args, timeout_seconds):
    """Supervise an internal process target; production passes only fixed dispatch."""
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(
        target=target,
        args=tuple(args) + (result_queue,),
        name="trustvault-analysis-child",
    )
    try:
        process.start()
        process.join(timeout_seconds)
        if process.is_alive():
            process.terminate()
            process.join(3)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(3)
            return {"ok": False, "code": "TIMEOUT",
                    "message": "Analysis exceeded the worker execution deadline and its child process was terminated."}
        try:
            result = result_queue.get(timeout=1)
        except Exception:
            return {"ok": False, "code": "WORKER_PROCESS_FAILED",
                    "message": "The isolated analysis process exited without a result."}
        if process.exitcode != 0 and result.get("ok"):
            return {"ok": False, "code": "WORKER_PROCESS_FAILED",
                    "message": "The isolated analysis process exited unsuccessfully."}
        return result
    except (OSError, RuntimeError) as error:
        return {"ok": False, "code": "WORKER_PROCESS_FAILED",
                "message": "Could not start or supervise the isolated analysis process ({})".format(type(error).__name__)}
    finally:
        if process.is_alive():
            process.terminate()
            process.join(3)
        result_queue.close()
        result_queue.join_thread()


class AnalysisWorker:
    """Bounded worker instance; deploy one instance per worker process."""

    def __init__(self, *, db_path=job_store.DEFAULT_DB_PATH,
                 evidence_root=job_store.DEFAULT_EVIDENCE_ROOT,
                 output_root=job_store.DEFAULT_OUTPUT_ROOT,
                 max_concurrent_jobs=MAX_CONCURRENT_JOBS,
                 max_execution_seconds=MAX_EXECUTION_SECONDS,
                 max_input_bytes=MAX_INPUT_BYTES,
                 max_frame_samples=MAX_FRAME_SUMMARY_SAMPLES,
                 max_output_bytes=MAX_OUTPUT_BYTES,
                 process_runner=None):
        limits = (max_concurrent_jobs, max_execution_seconds, max_input_bytes,
                  max_frame_samples, max_output_bytes)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in limits):
            raise ValueError("Worker limits must be finite positive numbers.")
        if int(max_concurrent_jobs) != max_concurrent_jobs:
            raise ValueError("max_concurrent_jobs must be an integer.")
        self.db_path = Path(db_path)
        self.evidence_root = Path(evidence_root).resolve()
        self.output_root = Path(output_root).resolve()
        self.max_concurrent_jobs = int(max_concurrent_jobs)
        self.max_execution_seconds = float(max_execution_seconds)
        self.max_input_bytes = int(max_input_bytes)
        self.max_frame_samples = int(max_frame_samples)
        self.max_output_bytes = int(max_output_bytes)
        self._runner = process_runner or _run_isolated_operation
        self._slots = threading.BoundedSemaphore(self.max_concurrent_jobs)

    def run_job(self, job_id):
        """Claim and execute one queued job; request inputs contain no paths."""
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            return self._failure("INVALID_JOB_ID", "A validated analysis job ID is required.")
        if not self._slots.acquire(blocking=False):
            return self._failure("WORKER_CAPACITY", "The worker has reached its configured concurrency limit.")
        try:
            return self._run_claimed_job(job_id)
        finally:
            self._slots.release()

    def _run_claimed_job(self, job_id):
        try:
            job = job_store.get_analysis_job(job_id, db_path=self.db_path)
        except job_store.AnalysisJobError as error:
            return self._failure(error.code, str(error))
        if job is None:
            return self._failure("JOB_NOT_FOUND", "The analysis job does not exist.")
        if job["status"] != "QUEUED":
            code = "JOB_ALREADY_RUNNING" if job["status"] == "RUNNING" else "INVALID_JOB_STATUS"
            return self._failure(code, "Only a QUEUED job can be executed; current status is {}.".format(job["status"]))

        output_dir, manifest, error = self._load_manifest(job, job_id)
        if error:
            return error
        operation = manifest.get("operation")
        if operation == "regional_sequence":
            return self._fail_queued(job_id, "OPERATION_UNAVAILABLE",
                                     "Regional sequence analysis has no safe callable implementation.")
        try:
            normalized_config = AnalysisService._validate_configuration(
                operation, manifest.get("configuration")
            )
            if normalized_config != manifest.get("configuration"):
                raise ValueError("Manifest configuration is not in canonical validated form.")
        except (KeyError, TypeError, ValueError) as error:
            return self._fail_queued(job_id, "INVALID_CONFIGURATION", str(error))

        try:
            verified = job_store.verify_registered_evidence(
                job["evidence_id"], db_path=self.db_path,
                evidence_root=self.evidence_root,
                max_input_bytes=self.max_input_bytes,
            )
        except job_store.AnalysisJobError as error:
            return self._fail_queued(job_id, error.code, str(error))
        if (verified["actual_input_sha256"] != job["input_sha256"]
                or verified["actual_input_sha256"] != manifest.get("actual_input_sha256")
                or verified["registered_filename"] != manifest.get("registered_filename")):
            return self._fail_queued(job_id, "EVIDENCE_HASH_MISMATCH",
                                     "Current evidence provenance does not match the queued job manifest.")

        try:
            claimed = job_store.transition_analysis_job(job_id, "RUNNING", db_path=self.db_path)
        except job_store.AnalysisJobError as error:
            code = "JOB_ALREADY_RUNNING" if error.code == "INVALID_STATUS_TRANSITION" else error.code
            return self._failure(code, str(error))

        timeout = self.max_execution_seconds
        configuration = dict(normalized_config)
        if operation == "metadata":
            # Keep FFprobe's own subprocess timeout below the outer process deadline.
            configuration["timeout_seconds"] = min(configuration["timeout_seconds"], max(1, timeout - 2))
        try:
            outcome = self._runner(
                operation, verified["path"], configuration, output_dir,
                timeout, self.max_frame_samples, self.max_output_bytes,
            )
            if not isinstance(outcome, dict) or not outcome.get("ok"):
                code = outcome.get("code", "ANALYSIS_FAILED") if isinstance(outcome, dict) else "ANALYSIS_FAILED"
                message = outcome.get("message", "Analysis failed.") if isinstance(outcome, dict) else "Analysis process returned an invalid result."
                return self._fail_running(job_id, code, message)
            artifacts = outcome.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                return self._fail_running(job_id, "OUTPUT_ARTIFACT_MISSING", "Analysis produced no artifact references.")
            expected_artifact = "metadata.json" if operation == "metadata" else "frame_summary.json"
            artifact_error = self._validate_artifacts(output_dir, artifacts, expected_artifact)
            if artifact_error:
                return self._fail_running(job_id, artifact_error["error"]["code"],
                                          artifact_error["error"]["message"])
            try:
                verified_after = job_store.verify_registered_evidence(
                    job["evidence_id"], db_path=self.db_path,
                    evidence_root=self.evidence_root,
                    max_input_bytes=self.max_input_bytes,
                )
            except job_store.AnalysisJobError as error:
                return self._fail_running(job_id, "EVIDENCE_CHANGED_DURING_ANALYSIS", str(error))
            if verified_after["actual_input_sha256"] != verified["actual_input_sha256"]:
                return self._fail_running(job_id, "EVIDENCE_CHANGED_DURING_ANALYSIS",
                                          "The registered evidence changed while the analysis was running.")
            completed = job_store.transition_analysis_job(
                job_id, "COMPLETED", db_path=self.db_path,
                output_artifacts=artifacts,
            )
            return {"ok": True, "job": completed, "artifacts": artifacts}
        except job_store.AnalysisJobError as error:
            return self._fail_running(job_id, error.code, str(error))
        except BaseException as error:
            return self._fail_running(job_id, "WORKER_EXCEPTION",
                                      "Worker failed safely ({})".format(type(error).__name__))

    def _load_manifest(self, job, job_id):
        expected_dir = self.output_root / job_id
        try:
            raw_output_dir = Path(job["output_directory"])
            raw_manifest_path = Path(job["manifest_path"])
            if _is_link_or_junction(raw_output_dir) or _is_link_or_junction(raw_manifest_path):
                return None, None, self._failure("UNSAFE_OUTPUT_PATH", "Links are not allowed for job directories or manifests.")
            if os.path.normcase(os.path.abspath(raw_output_dir)) != os.path.normcase(os.path.abspath(expected_dir)):
                return None, None, self._failure("UNSAFE_OUTPUT_PATH", "The job output directory is outside the configured root.")
            if raw_manifest_path.parent != raw_output_dir or not re.fullmatch(r"manifest_\d{4}\.json", raw_manifest_path.name):
                return None, None, self._failure("INVALID_MANIFEST", "The manifest path is not an approved job snapshot path.")
            output_dir = raw_output_dir.resolve(strict=True)
            manifest_path = raw_manifest_path.resolve(strict=True)
            try:
                inside_root = os.path.commonpath((str(self.output_root), str(output_dir))) == str(self.output_root)
            except ValueError:
                inside_root = False
            if not inside_root:
                return None, None, self._failure("UNSAFE_OUTPUT_PATH", "The job output directory is outside the configured root.")
            if os.path.commonpath((str(output_dir), str(manifest_path))) != str(output_dir):
                return None, None, self._failure("INVALID_MANIFEST", "The manifest path is outside the job directory.")
            if not output_dir.is_dir() or not manifest_path.is_file():
                return None, None, self._failure("INVALID_MANIFEST", "The job output directory or manifest is missing.")
            if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
                return None, None, self._failure("INVALID_MANIFEST", "The job manifest exceeds the permitted size.")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Manifest must be a JSON object.")
            expected = {
                "job_id": job_id,
                "evidence_id": job["evidence_id"],
                "actual_input_sha256": job["input_sha256"],
                "registered_sha256": job["input_sha256"],
                "operation": job["operation"],
                "status": "QUEUED",
            }
            if any(manifest.get(key) != value for key, value in expected.items()):
                raise ValueError("Manifest values do not match the persisted queued job.")
            if not isinstance(manifest.get("configuration"), dict):
                raise ValueError("Manifest has no valid operation configuration.")
            return output_dir, manifest, None
        except (OSError, ValueError, json.JSONDecodeError) as error:
            return None, None, self._failure("INVALID_MANIFEST", "Could not validate the queued job manifest ({})".format(type(error).__name__))

    def _validate_artifacts(self, output_dir, artifacts, expected_artifact):
        total_bytes = 0
        seen = set()
        output_dir = output_dir.resolve()
        for candidate in output_dir.rglob("*"):
            if _is_link_or_junction(candidate):
                return self._failure("UNSAFE_OUTPUT_PATH", "Symbolic links are not allowed in a job output directory.")
            is_manifest_snapshot = candidate.parent == output_dir and re.fullmatch(r"manifest_\d{4}\.json", candidate.name)
            if candidate.is_dir() and candidate != output_dir:
                return self._failure("UNSAFE_OUTPUT_PATH", "Nested directories are not allowed in a job output directory.")
            if candidate.is_file() and not is_manifest_snapshot:
                try:
                    if os.path.commonpath((str(output_dir), str(candidate.resolve()))) != str(output_dir):
                        return self._failure("UNSAFE_OUTPUT_PATH", "An output file escapes the job output directory.")
                except ValueError:
                    return self._failure("UNSAFE_OUTPUT_PATH", "An output file escapes the job output directory.")
                total_bytes += candidate.stat().st_size
                if total_bytes > self.max_output_bytes:
                    return self._failure("OUTPUT_SIZE_LIMIT_EXCEEDED", "Job output files exceed the configured output-size limit.")
                if candidate.parent != output_dir or candidate.name != expected_artifact:
                    return self._failure("UNEXPECTED_OUTPUT_FILE", "The worker created an unapproved output file.")
        for reference in artifacts:
            if not isinstance(reference, str) or not reference or reference in seen:
                return self._failure("OUTPUT_ARTIFACT_INVALID", "Artifact references must be unique relative paths.")
            if "\\" in reference or "/" in reference or Path(reference).is_absolute():
                candidate = (output_dir / reference).resolve()
                try:
                    if os.path.commonpath((str(output_dir), str(candidate))) != str(output_dir):
                        return self._failure("UNSAFE_OUTPUT_PATH", "An artifact path escapes the job output directory.")
                except ValueError:
                    return self._failure("UNSAFE_OUTPUT_PATH", "An artifact path escapes the job output directory.")
                return self._failure("OUTPUT_ARTIFACT_INVALID", "Artifact references must use the operation's approved filename.")
            seen.add(reference)
            path = (output_dir / reference).resolve()
            try:
                if os.path.commonpath((str(output_dir.resolve()), str(path))) != str(output_dir.resolve()):
                    return self._failure("UNSAFE_OUTPUT_PATH", "An artifact path escapes the job output directory.")
            except ValueError:
                return self._failure("UNSAFE_OUTPUT_PATH", "An artifact path escapes the job output directory.")
            if not path.is_file():
                return self._failure("OUTPUT_ARTIFACT_MISSING", "An expected analysis artifact is missing.")
            if reference != expected_artifact:
                return self._failure("OUTPUT_ARTIFACT_INVALID", "Artifact references must use the operation's approved filename.")
        return None

    def _fail_queued(self, job_id, code, message):
        try:
            row = job_store.transition_analysis_job(
                job_id, "FAILED", db_path=self.db_path,
                error_code=code, error_message=message,
            )
            return {"ok": False, "error": {"code": code, "message": message}, "job": row}
        except job_store.AnalysisJobError as error:
            return self._failure(error.code, str(error))

    def _fail_running(self, job_id, code, message):
        try:
            row = job_store.transition_analysis_job(
                job_id, "FAILED", db_path=self.db_path,
                error_code=code, error_message=message,
            )
            return {"ok": False, "error": {"code": code, "message": message}, "job": row}
        except job_store.AnalysisJobError as error:
            return self._failure(error.code, str(error))

    def cancel_queued_job(self, job_id):
        """Cancel only queued jobs; running child processes are not interrupted here."""
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            return self._failure("INVALID_JOB_ID", "A validated analysis job ID is required.")
        try:
            row = job_store.transition_analysis_job(job_id, "CANCELLED", db_path=self.db_path)
            return {"ok": True, "job": row}
        except job_store.AnalysisJobError as error:
            return self._failure(error.code, str(error))

    def recover_interrupted_job(self, job_id, *, worker_stopped=False):
        """Manually fail an orphaned RUNNING job after its worker is confirmed stopped.

        No automatic retry occurs. The operator must first stop/confirm the
        dedicated worker process, so an active job is never mislabeled orphaned.
        """
        if worker_stopped is not True:
            return self._failure("WORKER_STOP_CONFIRMATION_REQUIRED",
                                 "Confirm the worker process is stopped before recovering a RUNNING job.")
        try:
            row = job_store.get_analysis_job(job_id, db_path=self.db_path)
            if row is None:
                return self._failure("JOB_NOT_FOUND", "The analysis job does not exist.")
            if row["status"] != "RUNNING":
                return self._failure("INVALID_JOB_STATUS", "Only an orphaned RUNNING job can be recovered.")
            reservation_path = self.output_root / ".worker.launch"
            lock_path = self.output_root / ".worker.lock"
            if _is_link_or_junction(reservation_path) or _is_link_or_junction(lock_path):
                return self._failure("UNSAFE_WORKER_LOCK", "Worker lock paths are unsafe; inspect them before recovery.")
            if reservation_path.exists():
                return self._failure("WORKER_LAUNCH_IN_PROGRESS",
                                     "A worker launch reservation exists; confirm startup is finished before recovery.")
            if lock_path.exists():
                try:
                    probe = FileLock(str(lock_path), timeout=0)
                    probe.acquire(timeout=0)
                    probe.release()
                except Timeout:
                    return self._failure("WORKER_STILL_ACTIVE",
                                         "The worker lock is held; this job cannot be recovered while a worker is active.")
                except OSError:
                    return self._failure("WORKER_LOCK_UNAVAILABLE",
                                         "The worker lock could not be checked; recovery was not performed.")
            failed = job_store.transition_analysis_job(
                job_id, "FAILED", db_path=self.db_path,
                error_code="WORKER_INTERRUPTED",
                error_message="Worker interruption confirmed; job was not retried.",
            )
            return {"ok": False, "error": {"code": "WORKER_INTERRUPTED",
                                            "message": "Interrupted job marked FAILED; no retry was attempted."},
                    "job": failed}
        except job_store.AnalysisJobError as error:
            return self._failure(error.code, str(error))

    @staticmethod
    def _failure(code, message):
        return {"ok": False, "error": {"code": code, "message": message}, "job": None}
