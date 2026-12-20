"""Validated preparation of analysis jobs for a later worker.

This module does not execute video analysis, accept file paths from requests,
start background work, or expose Flask routes. Evidence paths and output roots
are deployment configuration; callers provide only an evidence ID, operation,
and operation-specific JSON configuration.
"""

import math
import os
from pathlib import Path

from database import analysis_jobs as job_store


OPERATION_SPECS = {
    "metadata": {
        "callable": "video_analysis.metadata_analyzer.analyze_video_metadata(path, ffprobe_path=None, timeout=30)",
        "available": True,
        "configuration": {"timeout_seconds": {"type": "number", "default": 30, "minimum": 1, "maximum": 60}},
        "result": "Metadata dictionary with per-field source and timestamp provenance.",
        "notes": "FFprobe path is deployment configuration and is not accepted from the request.",
    },
    "frame_summary": {
        "callable": "video_analysis.frame_analyzer.analyze_video_frames(file_path, interval_seconds=5)",
        "available": True,
        "configuration": {"interval_seconds": {"type": "number", "default": 5, "minimum": 0.5, "maximum": 60}},
        "result": "Status, video metadata, and sampled frame hashes/brightness in frame_details.",
        "notes": "The existing function samples to end-of-video and returns all sampled frame details in memory.",
    },
    "regional_sequence": {
        "callable": None,
        "available": False,
        "configuration": {
            "start_seconds": {"type": "number", "default": 0, "minimum": 0},
            "duration_seconds": {"type": "number", "default": 30, "minimum": 1, "maximum": 3600},
            "interval_seconds": {"type": "number", "default": 2, "minimum": 0.5, "maximum": 60},
        },
        "result": "Regional summary CSV, time-series CSV, and visualization.",
        "notes": "The regional residual sequence flow is currently inside regional_residual_analysis__main(), prompts with input(), and writes to a module-owned results directory. No safe callable service function exists yet.",
    },
}


class AnalysisService:
    """Validate evidence and prepare a QUEUED job without executing it."""

    def __init__(self, *, db_path=job_store.DEFAULT_DB_PATH,
                 evidence_root=job_store.DEFAULT_EVIDENCE_ROOT,
                 output_root=job_store.DEFAULT_OUTPUT_ROOT,
                 software_version="unversioned"):
        self.db_path = Path(db_path)
        self.evidence_root = Path(evidence_root).resolve()
        self.output_root = Path(output_root).resolve()
        self.software_version = str(software_version)
        try:
            if os.path.commonpath((str(self.evidence_root), str(self.output_root))) == str(self.evidence_root):
                raise ValueError("Analysis output root must be outside the registered evidence directory.")
        except ValueError as error:
            if str(error).startswith("Analysis output root"):
                raise
            raise ValueError("Evidence and output roots must be on the same filesystem path namespace.") from error

    @staticmethod
    def _number(value, key, minimum, maximum=None):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number.")
        if value < minimum or (maximum is not None and value > maximum):
            if maximum is None:
                raise ValueError(f"{key} must be at least {minimum}.")
            raise ValueError(f"{key} must be between {minimum} and {maximum}.")
        return value

    @classmethod
    def _validate_configuration(cls, operation, configuration):
        if configuration is None:
            configuration = {}
        if not isinstance(configuration, dict):
            raise ValueError("Configuration must be a JSON object.")
        specs = OPERATION_SPECS[operation]["configuration"]
        unknown = sorted(set(configuration) - set(specs))
        if unknown:
            raise ValueError(f"Unsupported configuration fields: {', '.join(unknown)}.")
        normalized = {}
        for key, spec in specs.items():
            value = configuration.get(key, spec["default"])
            normalized[key] = cls._number(value, key, spec["minimum"], spec.get("maximum"))
        return normalized

    def prepare_job(self, evidence_id, operation, configuration=None, *, job_id=None):
        """Return a structured result; never accept an evidence filesystem path."""
        if not isinstance(operation, str) or operation not in OPERATION_SPECS:
            return self._failure("INVALID_OPERATION", "The requested analysis operation is not allowed.")
        try:
            validated_config = self._validate_configuration(operation, configuration)
        except (TypeError, ValueError) as error:
            return self._failure("INVALID_CONFIGURATION", str(error))
        if not OPERATION_SPECS[operation]["available"]:
            return self._failure("OPERATION_UNAVAILABLE", OPERATION_SPECS[operation]["notes"])
        try:
            job = job_store.create_analysis_job(
                evidence_id,
                operation,
                db_path=self.db_path,
                evidence_root=self.evidence_root,
                output_root=self.output_root,
                job_id=job_id,
                software_version=self.software_version,
                configuration=validated_config,
            )
            output_dir = Path(job["output_directory"]).resolve()
            if os.path.commonpath((str(self.output_root), str(output_dir))) != str(self.output_root):
                return self._failure("UNSAFE_OUTPUT_PATH", "The generated job output path is outside the configured analysis root.")
            return {
                "ok": True,
                "job": {
                    "job_id": job["job_id"],
                    "evidence_id": job["evidence_id"],
                    "input_sha256": job["input_sha256"],
                    "operation": job["operation"],
                    "configuration": validated_config,
                    "status": job["status"],
                    "created_at": job["created_at"],
                    "output_directory": job["output_directory"],
                    "manifest_path": job["manifest_path"],
                    "execution_started": False,
                },
            }
        except job_store.AnalysisJobError as error:
            return self._failure(error.code, str(error))
        except (OSError, ValueError) as error:
            return self._failure("PREPARATION_FAILED", str(error))

    @staticmethod
    def _failure(code, message):
        return {"ok": False, "error": {"code": code, "message": message}, "job": None}
