import hashlib
import json
import sqlite3

import pytest

from database import analysis_jobs as jobs


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "isolated.sqlite"
    root = tmp_path / "uploads"
    root.mkdir()
    evidence_path = root / "registered_video.mp4"
    evidence_path.write_bytes(b"isolated evidence bytes")
    digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    connection = sqlite3.connect(db)
    connection.execute("""
        CREATE TABLE evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            sha256_hash TEXT NOT NULL,
            registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            digital_signature TEXT
        )
    """)
    connection.execute(
        "INSERT INTO evidence (id, filename, sha256_hash, digital_signature) VALUES (7, ?, ?, 'fixture-signature')",
        (evidence_path.name, digest),
    )
    connection.commit()
    connection.close()
    jobs.initialize_analysis_jobs(db)
    return {"db": db, "root": root, "file": evidence_path, "hash": digest,
            "output": tmp_path / "outputs"}


def create(store, **kwargs):
    return jobs.create_analysis_job(
        7, "metadata", db_path=store["db"], evidence_root=store["root"],
        output_root=store["output"], **kwargs,
    )


def error_code(code):
    return pytest.raises(jobs.AnalysisJobError, match=".*")


def test_separate_table_and_existing_evidence_row_are_preserved(store):
    connection = sqlite3.connect(store["db"])
    try:
        evidence_columns = [row[1] for row in connection.execute("PRAGMA table_info(evidence)")]
        evidence_row = connection.execute("SELECT id, filename, sha256_hash, digital_signature FROM evidence").fetchone()
        job_columns = [row[1] for row in connection.execute("PRAGMA table_info(analysis_jobs)")]
        foreign_keys = connection.execute("PRAGMA foreign_key_list(analysis_jobs)").fetchall()
    finally:
        connection.close()
    assert evidence_columns == ["id", "filename", "sha256_hash", "registered_at", "digital_signature"]
    assert evidence_row == (7, store["file"].name, store["hash"], "fixture-signature")
    assert job_columns == ["job_id", "evidence_id", "input_sha256", "operation", "status",
                           "created_at", "started_at", "completed_at", "error_code",
                           "error_message", "output_directory", "manifest_path"]
    assert foreign_keys[0][2:4] == ("evidence", "evidence_id")


def test_job_creation_verifies_exact_bytes_and_writes_queued_manifest(store):
    record = create(store, job_id="job_create_0001", software_version="test-build")
    manifest_path = __import__("pathlib").Path(record["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert record["status"] == "QUEUED"
    assert record["input_sha256"] == store["hash"]
    assert manifest["registered_filename"] == store["file"].name
    assert manifest["registered_sha256"] == manifest["actual_input_sha256"] == store["hash"]
    assert manifest["operation"] == "metadata"
    assert manifest["software_version"] == "test-build"
    assert manifest["configuration_version"] == jobs.CONFIGURATION_VERSION
    assert manifest["status"] == "QUEUED" and manifest["final_status"] is None


def test_invalid_evidence_reference_is_rejected(store):
    with pytest.raises(jobs.AnalysisJobError) as error:
        jobs.create_analysis_job(999, "metadata", db_path=store["db"],
                                 evidence_root=store["root"], output_root=store["output"])
    assert error.value.code == "EVIDENCE_NOT_FOUND"


def test_missing_file_and_hash_mismatch_are_rejected_without_modifying_file(store):
    original = store["file"].read_bytes()
    store["file"].write_bytes(b"changed bytes")
    changed = store["file"].read_bytes()
    with pytest.raises(jobs.AnalysisJobError) as error:
        create(store, job_id="hash_mismatch_0001")
    assert error.value.code == "EVIDENCE_HASH_MISMATCH"
    assert store["file"].read_bytes() == changed
    store["file"].unlink()
    with pytest.raises(jobs.AnalysisJobError) as error:
        create(store, job_id="missing_file_0001")
    assert error.value.code == "EVIDENCE_FILE_MISSING"
    assert original != changed


def test_invalid_operation_is_rejected(store):
    with pytest.raises(jobs.AnalysisJobError) as error:
        jobs.create_analysis_job(7, "generate_keys", db_path=store["db"],
                                 evidence_root=store["root"], output_root=store["output"])
    assert error.value.code == "INVALID_OPERATION"


def test_duplicate_job_id_is_rejected(store):
    create(store, job_id="duplicate_job_0001")
    with pytest.raises(jobs.AnalysisJobError) as error:
        create(store, job_id="duplicate_job_0001")
    assert error.value.code == "DUPLICATE_JOB_ID"


def test_manifest_snapshots_are_immutable_and_status_transitions_are_checked(store):
    row = create(store, job_id="job_transition_001")
    first_path = __import__("pathlib").Path(row["manifest_path"])
    first_bytes = first_path.read_bytes()
    row = jobs.transition_analysis_job(row["job_id"], "RUNNING", db_path=store["db"])
    running_path = __import__("pathlib").Path(row["manifest_path"])
    running = json.loads(running_path.read_text(encoding="utf-8"))
    assert running["processing_started_at"]
    assert first_path.read_bytes() == first_bytes

    artifact = __import__("pathlib").Path(row["output_directory"]) / "report.json"
    artifact.write_text("{}", encoding="utf-8")
    row = jobs.transition_analysis_job(row["job_id"], "COMPLETED", db_path=store["db"],
                                       output_artifacts=["report.json"])
    terminal = json.loads(__import__("pathlib").Path(row["manifest_path"]).read_text(encoding="utf-8"))
    assert row["status"] == "COMPLETED" and terminal["final_status"] == "COMPLETED"
    assert terminal["processing_started_at"] and terminal["processing_completed_at"]
    assert terminal["output_artifacts"] == ["report.json"]
    assert first_path.read_bytes() == first_bytes
    with pytest.raises(jobs.AnalysisJobError) as error:
        jobs.transition_analysis_job(row["job_id"], "RUNNING", db_path=store["db"])
    assert error.value.code == "INVALID_STATUS_TRANSITION"


def test_completed_job_requires_existing_output_inside_job_directory(store):
    row = create(store, job_id="job_missing_output")
    jobs.transition_analysis_job(row["job_id"], "RUNNING", db_path=store["db"])
    with pytest.raises(jobs.AnalysisJobError) as error:
        jobs.transition_analysis_job(row["job_id"], "COMPLETED", db_path=store["db"],
                                     output_artifacts=["missing.pdf"])
    assert error.value.code == "OUTPUT_ARTIFACT_MISSING"


def test_database_failure_is_reported_and_original_evidence_is_untouched(store, monkeypatch):
    before = store["file"].read_bytes()
    monkeypatch.setattr(jobs, "_connect", lambda *_: (_ for _ in ()).throw(sqlite3.OperationalError("fixture failure")))
    with pytest.raises(jobs.AnalysisJobError) as error:
        create(store, job_id="database_failure_001")
    assert error.value.code == "DATABASE_ERROR"
    assert store["file"].read_bytes() == before
