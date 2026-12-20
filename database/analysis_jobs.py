"""Isolated persistence and provenance for future video-analysis jobs.

This module does not start workers or register Flask routes. Callers must
explicitly initialize the separate table and pass the registered evidence
directory. Existing evidence rows are read for preflight and never updated.
"""

import hashlib
import hmac
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "trustvault.db"
DEFAULT_EVIDENCE_ROOT = PROJECT_ROOT / "uploads"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "video_analysis" / "results" / "jobs"
CONFIGURATION_VERSION = "analysis-job-config-v1"

ALLOWED_OPERATIONS = frozenset({
    "metadata",
    "frame_summary",
    "regional_sequence",
})
STATUSES = frozenset({"QUEUED", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"})
TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
TRANSITIONS = {
    "QUEUED": frozenset({"RUNNING", "FAILED", "CANCELLED"}),
    "RUNNING": frozenset({"COMPLETED", "FAILED", "CANCELLED"}),
    "COMPLETED": frozenset(),
    "FAILED": frozenset(),
    "CANCELLED": frozenset(),
}


class AnalysisJobError(Exception):
    """A safe, stable error code plus a user-safe message."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path):
    try:
        connection = sqlite3.connect(str(db_path), timeout=5)
    except sqlite3.Error as error:
        raise AnalysisJobError("DATABASE_ERROR", "Could not open the analysis job database.") from error
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def initialize_analysis_jobs(db_path=DEFAULT_DB_PATH):
    """Create only the separate analysis_jobs table and its indexes."""
    connection = _connect(db_path)
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS analysis_jobs (
                job_id TEXT PRIMARY KEY,
                evidence_id INTEGER NOT NULL,
                input_sha256 TEXT NOT NULL CHECK(length(input_sha256) = 64),
                operation TEXT NOT NULL CHECK(operation IN ('metadata', 'frame_summary', 'regional_sequence')),
                status TEXT NOT NULL CHECK(status IN ('QUEUED', 'RUNNING', 'COMPLETED', 'FAILED', 'CANCELLED')),
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                error_code TEXT,
                error_message TEXT,
                output_directory TEXT NOT NULL,
                manifest_path TEXT NOT NULL,
                FOREIGN KEY (evidence_id) REFERENCES evidence(id) ON DELETE RESTRICT
            )
        """)
        connection.execute("CREATE INDEX IF NOT EXISTS idx_analysis_jobs_evidence_created ON analysis_jobs(evidence_id, created_at)")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_analysis_jobs_status_created ON analysis_jobs(status, created_at)")
        connection.commit()
    except sqlite3.Error as error:
        connection.rollback()
        raise AnalysisJobError("DATABASE_ERROR", "Could not initialize the analysis job table.") from error
    finally:
        connection.close()


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_registered_file(filename, evidence_root):
    root = Path(evidence_root).resolve()
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise AnalysisJobError("EVIDENCE_FILE_MISSING", "The registered evidence path is invalid.")
    path = (root / filename).resolve()
    try:
        if os.path.commonpath((str(root), str(path))) != str(root):
            raise AnalysisJobError("EVIDENCE_FILE_MISSING", "The registered evidence path is invalid.")
    except ValueError as error:
        raise AnalysisJobError("EVIDENCE_FILE_MISSING", "The registered evidence path is invalid.") from error
    if not path.is_file():
        raise AnalysisJobError("EVIDENCE_FILE_MISSING", "The registered evidence file is missing.")
    return path


def _load_verified_evidence(connection, evidence_id, evidence_root, max_input_bytes=None):
    if isinstance(evidence_id, bool) or not isinstance(evidence_id, int) or evidence_id <= 0:
        raise AnalysisJobError("EVIDENCE_NOT_FOUND", "A valid registered evidence ID is required.")
    try:
        row = connection.execute(
            "SELECT filename, sha256_hash FROM evidence WHERE id = ?", (evidence_id,)
        ).fetchone()
    except sqlite3.Error as error:
        raise AnalysisJobError("DATABASE_ERROR", "Could not read the registered evidence record.") from error
    if row is None:
        raise AnalysisJobError("EVIDENCE_NOT_FOUND", "The evidence ID is not registered.")
    path = _resolve_registered_file(row["filename"], evidence_root)
    size_bytes = path.stat().st_size
    if max_input_bytes is not None and size_bytes > max_input_bytes:
        raise AnalysisJobError("INPUT_SIZE_LIMIT_EXCEEDED", "The registered evidence exceeds the configured worker input-size limit.")
    registered_hash = str(row["sha256_hash"] or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", registered_hash):
        raise AnalysisJobError("EVIDENCE_HASH_MISMATCH", "The registered evidence hash is invalid.")
    actual_hash = _hash_file(path)
    if not hmac.compare_digest(actual_hash, registered_hash):
        raise AnalysisJobError("EVIDENCE_HASH_MISMATCH", "The evidence file no longer matches its registered SHA-256 hash.")
    return row["filename"], registered_hash, actual_hash, path


def verify_registered_evidence(evidence_id, *, db_path=DEFAULT_DB_PATH,
                              evidence_root=DEFAULT_EVIDENCE_ROOT,
                              max_input_bytes=None):
    """Resolve a registered file from DB metadata and verify its current hash."""
    connection = _connect(db_path)
    try:
        filename, registered_hash, actual_hash, path = _load_verified_evidence(
            connection, evidence_id, evidence_root, max_input_bytes=max_input_bytes
        )
        size_bytes = path.stat().st_size
        return {
            "evidence_id": evidence_id,
            "registered_filename": filename,
            "registered_sha256": registered_hash,
            "actual_input_sha256": actual_hash,
            "path": path,
            "size_bytes": size_bytes,
        }
    except sqlite3.Error as error:
        raise AnalysisJobError("DATABASE_ERROR", "Could not verify the registered evidence record.") from error
    except OSError as error:
        raise AnalysisJobError("EVIDENCE_FILE_MISSING", "The registered evidence file could not be read.") from error
    finally:
        connection.close()


def _write_json_exclusive(path, data):
    path = Path(path)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def create_analysis_job(evidence_id, operation, *, db_path=DEFAULT_DB_PATH,
                        evidence_root=DEFAULT_EVIDENCE_ROOT,
                        output_root=DEFAULT_OUTPUT_ROOT, job_id=None,
                        software_version="unversioned",
                        configuration_version=CONFIGURATION_VERSION,
                        configuration=None):
    """Verify registered bytes and create QUEUED row plus immutable manifest v1."""
    if not isinstance(operation, str) or operation not in ALLOWED_OPERATIONS:
        raise AnalysisJobError("INVALID_OPERATION", "The requested analysis operation is not allowed.")
    if configuration is None:
        configuration = {}
    if not isinstance(configuration, dict):
        raise AnalysisJobError("INVALID_CONFIGURATION", "Analysis configuration must be a JSON object.")
    try:
        configuration = json.loads(json.dumps(configuration, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise AnalysisJobError("INVALID_CONFIGURATION", "Analysis configuration must contain finite JSON values.") from error
    job_id = str(job_id or uuid.uuid4().hex)
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", job_id):
        raise AnalysisJobError("INVALID_JOB_ID", "The job ID has an invalid format.")
    created_at = _utc_now()
    output_dir = Path(output_root).resolve() / job_id
    manifest_path = output_dir / "manifest_0001.json"
    connection = None
    created_output = False
    try:
        connection = _connect(db_path)
        registered_filename, registered_hash, actual_hash, _ = _load_verified_evidence(
            connection, evidence_id, evidence_root
        )
        if connection.execute("SELECT 1 FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone():
            raise AnalysisJobError("DUPLICATE_JOB_ID", "That analysis job ID already exists.")
        output_dir.mkdir(parents=True, exist_ok=False)
        created_output = True
        manifest = {
            "manifest_version": 1,
            "job_id": job_id,
            "evidence_id": evidence_id,
            "registered_filename": registered_filename,
            "registered_sha256": registered_hash,
            "actual_input_sha256": actual_hash,
            "operation": operation,
            "configuration": configuration,
            "software_version": str(software_version),
            "configuration_version": str(configuration_version),
            "job_created_at": created_at,
            "processing_started_at": None,
            "processing_completed_at": None,
            "output_artifacts": [],
            "status": "QUEUED",
            "final_status": None,
        }
        _write_json_exclusive(manifest_path, manifest)
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("""
            INSERT INTO analysis_jobs
                (job_id, evidence_id, input_sha256, operation, status, created_at,
                 output_directory, manifest_path)
            VALUES (?, ?, ?, ?, 'QUEUED', ?, ?, ?)
        """, (job_id, evidence_id, actual_hash, operation, created_at,
              str(output_dir), str(manifest_path)))
        connection.commit()
        return dict(connection.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone())
    except AnalysisJobError:
        if connection is not None:
            connection.rollback()
        if created_output:
            _remove_created_output(output_dir)
        raise
    except sqlite3.IntegrityError as error:
        if connection is not None:
            connection.rollback()
        if created_output:
            _remove_created_output(output_dir)
        if "job_id" in str(error).lower() or "unique" in str(error).lower():
            raise AnalysisJobError("DUPLICATE_JOB_ID", "That analysis job ID already exists.") from error
        raise AnalysisJobError("DATABASE_ERROR", "Could not create the analysis job record.") from error
    except (sqlite3.Error, OSError) as error:
        if connection is not None:
            connection.rollback()
        if created_output:
            _remove_created_output(output_dir)
        if isinstance(error, FileExistsError):
            if output_dir.exists():
                raise AnalysisJobError("DUPLICATE_JOB_ID", "That analysis job ID already exists or has a reserved output folder.") from error
            raise AnalysisJobError("OUTPUT_DIRECTORY_ERROR", "Could not create the isolated analysis output directory.") from error
        if isinstance(error, OSError):
            raise AnalysisJobError("OUTPUT_DIRECTORY_ERROR", "Could not create the isolated job manifest or output directory.") from error
        raise AnalysisJobError("DATABASE_ERROR", "Could not create the analysis job and its manifest.") from error
    finally:
        if connection is not None:
            connection.close()


def _remove_created_output(output_dir):
    """Remove only the new job directory created by this failed call."""
    path = Path(output_dir)
    try:
        if path.is_dir():
            for child in path.iterdir():
                if child.is_file():
                    child.unlink()
            path.rmdir()
    except OSError:
        # The DB error remains primary; an orphaned new job folder can be
        # inspected and cleaned by a later maintenance operation.
        pass


def get_analysis_job(job_id, *, db_path=DEFAULT_DB_PATH):
    connection = _connect(db_path)
    try:
        row = connection.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None
    except sqlite3.Error as error:
        raise AnalysisJobError("DATABASE_ERROR", "Could not read the analysis job.") from error
    finally:
        connection.close()


def list_analysis_jobs(*, db_path=DEFAULT_DB_PATH, limit=100):
    """Return recent analysis jobs without exposing evidence file contents."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise AnalysisJobError("INVALID_LIMIT", "The requested job list size is invalid.")
    connection = _connect(db_path)
    try:
        rows = connection.execute(
            "SELECT * FROM analysis_jobs ORDER BY created_at DESC, job_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as error:
        raise AnalysisJobError("DATABASE_ERROR", "Could not list analysis jobs.") from error
    finally:
        connection.close()


def transition_analysis_job(job_id, new_status, *, db_path=DEFAULT_DB_PATH,
                            error_code=None, error_message=None,
                            output_artifacts=None):
    """Append an immutable manifest snapshot and update only the job row."""
    new_status = str(new_status).upper()
    if new_status not in STATUSES:
        raise AnalysisJobError("INVALID_STATUS", "The requested job status is invalid.")
    connection = _connect(db_path)
    new_manifest_path = None
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise AnalysisJobError("JOB_NOT_FOUND", "The analysis job does not exist.")
        if new_status not in TRANSITIONS[row["status"]]:
            raise AnalysisJobError("INVALID_STATUS_TRANSITION", "That analysis job status transition is not allowed.")
        artifacts = list(output_artifacts or [])
        output_dir = Path(row["output_directory"]).resolve()
        if new_status == "COMPLETED":
            if not artifacts:
                raise AnalysisJobError("OUTPUT_ARTIFACT_MISSING", "A completed job must reference at least one output artifact.")
            for artifact in artifacts:
                candidate = (output_dir / str(artifact)).resolve()
                try:
                    inside = os.path.commonpath((str(output_dir), str(candidate))) == str(output_dir)
                except ValueError:
                    inside = False
                if not inside or not candidate.is_file():
                    raise AnalysisJobError("OUTPUT_ARTIFACT_MISSING", "A referenced job output artifact is missing or outside the job folder.")
        previous_manifest_path = Path(row["manifest_path"])
        with previous_manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        previous_version = int(manifest.get("manifest_version", 1))
        manifest["manifest_version"] = previous_version + 1
        now = _utc_now()
        manifest["status"] = new_status
        manifest["final_status"] = new_status if new_status in TERMINAL_STATUSES else None
        if new_status == "RUNNING" and not manifest.get("processing_started_at"):
            manifest["processing_started_at"] = now
        if new_status in TERMINAL_STATUSES:
            manifest["processing_completed_at"] = now
        if new_status == "COMPLETED":
            manifest["output_artifacts"] = artifacts
        if error_code:
            manifest["error_code"] = str(error_code)[:100]
        if error_message:
            manifest["error_message"] = str(error_message)[:1000]
        new_manifest_path = output_dir / f"manifest_{previous_version + 1:04d}.json"
        _write_json_exclusive(new_manifest_path, manifest)
        started_at = row["started_at"] or (now if new_status == "RUNNING" else None)
        completed_at = now if new_status in TERMINAL_STATUSES else None
        connection.execute("""
            UPDATE analysis_jobs
            SET status = ?, started_at = ?, completed_at = ?, error_code = ?,
                error_message = ?, manifest_path = ?
            WHERE job_id = ?
        """, (new_status, started_at, completed_at,
              str(error_code)[:100] if error_code else None,
              str(error_message)[:1000] if error_message else None,
              str(new_manifest_path), job_id))
        connection.commit()
        return dict(connection.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone())
    except AnalysisJobError:
        connection.rollback()
        if new_manifest_path and new_manifest_path.exists():
            new_manifest_path.unlink()
        raise
    except (sqlite3.Error, OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        connection.rollback()
        if new_manifest_path and new_manifest_path.exists():
            new_manifest_path.unlink()
        raise AnalysisJobError("DATABASE_ERROR", "Could not update the analysis job and manifest.") from error
    finally:
        connection.close()
