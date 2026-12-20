import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from database import analysis_jobs
from video_analysis.service import AnalysisService, OPERATION_SPECS


@pytest.fixture
def service_fixture(tmp_path):
    db_path = tmp_path / "isolated.sqlite"
    evidence_root = tmp_path / "evidence"
    output_root = tmp_path / "job-output"
    evidence_root.mkdir()
    evidence_file = evidence_root / "registered_clip.mp4"
    evidence_file.write_bytes(b"synthetic immutable evidence")
    digest = hashlib.sha256(evidence_file.read_bytes()).hexdigest()
    connection = sqlite3.connect(db_path)
    connection.execute("""
        CREATE TABLE evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            sha256_hash TEXT NOT NULL,
            registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            digital_signature TEXT
        )
    """)
    connection.execute("INSERT INTO evidence (id, filename, sha256_hash) VALUES (12, ?, ?)",
                       (evidence_file.name, digest))
    connection.commit()
    connection.close()
    analysis_jobs.initialize_analysis_jobs(db_path)
    service = AnalysisService(db_path=db_path, evidence_root=evidence_root,
                              output_root=output_root, software_version="test-build")
    return {"service": service, "db": db_path, "root": evidence_root,
            "output": output_root, "file": evidence_file, "digest": digest}


def test_valid_metadata_request_creates_queued_job_with_provenance(service_fixture):
    fixture = service_fixture
    before = fixture["file"].read_bytes()
    result = fixture["service"].prepare_job(12, "metadata", {"timeout_seconds": 15})
    assert result["ok"] is True
    job = result["job"]
    assert job["status"] == "QUEUED"
    assert job["execution_started"] is False
    assert job["input_sha256"] == fixture["digest"]
    assert Path(job["output_directory"]).is_dir()
    manifest = json.loads(Path(job["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["operation"] == "metadata"
    assert manifest["configuration"] == {"timeout_seconds": 15}
    assert manifest["actual_input_sha256"] == fixture["digest"]
    assert manifest["registered_filename"] == fixture["file"].name
    assert fixture["file"].read_bytes() == before


def test_frame_summary_uses_validated_configuration_and_separate_directory(service_fixture):
    service = service_fixture["service"]
    first = service.prepare_job(12, "frame_summary", {"interval_seconds": 2})
    second = service.prepare_job(12, "frame_summary")
    assert first["ok"] and second["ok"]
    assert first["job"]["configuration"] == {"interval_seconds": 2}
    assert first["job"]["output_directory"] != second["job"]["output_directory"]
    assert first["job"]["status"] == second["job"]["status"] == "QUEUED"


def test_service_never_accepts_a_filesystem_path_as_request_input(service_fixture):
    result = service_fixture["service"].prepare_job(
        12, "metadata", {"file_path": str(service_fixture["file"])}
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "INVALID_CONFIGURATION"


def test_unknown_evidence_id_is_rejected(service_fixture):
    result = service_fixture["service"].prepare_job(999, "metadata")
    assert result["ok"] is False
    assert result["error"]["code"] == "EVIDENCE_NOT_FOUND"


def test_missing_registered_file_is_rejected(service_fixture):
    service_fixture["file"].unlink()
    result = service_fixture["service"].prepare_job(12, "metadata")
    assert result["ok"] is False
    assert result["error"]["code"] == "EVIDENCE_FILE_MISSING"


def test_hash_mismatch_is_rejected_and_tampered_bytes_are_not_changed(service_fixture):
    fixture = service_fixture
    fixture["file"].write_bytes(b"different synthetic bytes")
    before = fixture["file"].read_bytes()
    result = fixture["service"].prepare_job(12, "metadata")
    assert result["ok"] is False
    assert result["error"]["code"] == "EVIDENCE_HASH_MISMATCH"
    assert fixture["file"].read_bytes() == before


def test_invalid_operation_and_configuration_are_rejected(service_fixture):
    service = service_fixture["service"]
    assert service.prepare_job(12, "shell", {})["error"]["code"] == "INVALID_OPERATION"
    assert service.prepare_job(12, "metadata", {"timeout_seconds": 1000})["error"]["code"] == "INVALID_CONFIGURATION"
    assert service.prepare_job(12, "metadata", {"timeout_seconds": True})["error"]["code"] == "INVALID_CONFIGURATION"
    assert service.prepare_job(12, "frame_summary", {"unknown": 1})["error"]["code"] == "INVALID_CONFIGURATION"


def test_regional_sequence_is_allowlisted_but_not_queued_without_a_callable(service_fixture):
    result = service_fixture["service"].prepare_job(
        12, "regional_sequence",
        {"start_seconds": 0, "duration_seconds": 20, "interval_seconds": 2},
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "OPERATION_UNAVAILABLE"
    assert OPERATION_SPECS["regional_sequence"]["callable"] is None


def test_invalid_job_id_cannot_escape_output_root(service_fixture):
    fixture = service_fixture
    result = fixture["service"].prepare_job(12, "metadata", job_id="../escaped_job")
    assert result["ok"] is False
    assert result["error"]["code"] == "INVALID_JOB_ID"
    assert not (fixture["output"].parent / "escaped_job").exists()


def test_output_directory_creation_failure_is_reported_without_touching_evidence(service_fixture, tmp_path):
    fixture = service_fixture
    blocking_file = tmp_path / "not_a_directory"
    blocking_file.write_text("fixture", encoding="utf-8")
    service = AnalysisService(db_path=fixture["db"], evidence_root=fixture["root"],
                              output_root=blocking_file)
    before = fixture["file"].read_bytes()
    result = service.prepare_job(12, "metadata")
    assert result["ok"] is False
    assert result["error"]["code"] == "OUTPUT_DIRECTORY_ERROR"
    assert fixture["file"].read_bytes() == before


def test_duplicate_job_id_returns_structured_failure(service_fixture):
    service = service_fixture["service"]
    first = service.prepare_job(12, "metadata", job_id="service_job_0001")
    second = service.prepare_job(12, "metadata", job_id="service_job_0001")
    assert first["ok"] is True
    assert second["ok"] is False
    assert second["error"]["code"] == "DUPLICATE_JOB_ID"


def test_database_failure_is_structured_and_registered_bytes_remain_unchanged(service_fixture, monkeypatch):
    fixture = service_fixture
    before = fixture["file"].read_bytes()
    def fail(*args, **kwargs):
        raise analysis_jobs.AnalysisJobError("DATABASE_ERROR", "isolated failure")
    monkeypatch.setattr(analysis_jobs, "create_analysis_job", fail)
    result = fixture["service"].prepare_job(12, "metadata")
    assert result["ok"] is False
    assert result["error"]["code"] == "DATABASE_ERROR"
    assert fixture["file"].read_bytes() == before


def test_analysis_table_addition_preserves_evidence_schema_and_row(service_fixture):
    connection = sqlite3.connect(service_fixture["db"])
    try:
        cols = [row[1] for row in connection.execute("PRAGMA table_info(evidence)")]
        row = connection.execute("SELECT id, filename, sha256_hash FROM evidence WHERE id = 12").fetchone()
        count = connection.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
        job_count = connection.execute("SELECT COUNT(*) FROM analysis_jobs").fetchone()[0]
    finally:
        connection.close()
    assert cols == ["id", "filename", "sha256_hash", "registered_at", "digital_signature"]
    assert row == (12, service_fixture["file"].name, service_fixture["digest"])
    assert count == 1
    assert job_count == 0  # This test itself used a separate fixture per test.


def test_operation_specs_name_actual_callables_without_invoking_them():
    assert "analyze_video_metadata(path, ffprobe_path=None, timeout=30)" in OPERATION_SPECS["metadata"]["callable"]
    assert "analyze_video_frames(file_path, interval_seconds=5)" in OPERATION_SPECS["frame_summary"]["callable"]
    assert OPERATION_SPECS["metadata"]["available"] is True
    assert OPERATION_SPECS["frame_summary"]["available"] is True
