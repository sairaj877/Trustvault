import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from database import analysis_jobs
from video_analysis.service import AnalysisService
from video_analysis.worker import (
    AnalysisWorker,
    estimate_frame_samples,
    _child_execute,
    _run_isolated_target,
)


@pytest.fixture
def worker_fixture(tmp_path):
    db_path = tmp_path / "worker.sqlite"
    evidence_root = tmp_path / "evidence"
    output_root = tmp_path / "job-runs"
    evidence_root.mkdir()
    evidence_file = evidence_root / "registered.mp4"
    evidence_file.write_bytes(b"synthetic registered evidence bytes")
    input_hash = hashlib.sha256(evidence_file.read_bytes()).hexdigest()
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
    connection.execute("INSERT INTO evidence (id, filename, sha256_hash) VALUES (3, ?, ?)",
                       (evidence_file.name, input_hash))
    connection.commit()
    connection.close()
    analysis_jobs.initialize_analysis_jobs(db_path)
    service = AnalysisService(db_path=db_path, evidence_root=evidence_root,
                              output_root=output_root, software_version="worker-test")
    return {"db": db_path, "root": evidence_root, "output": output_root,
            "file": evidence_file, "hash": input_hash, "service": service}


def prepare(fixture, operation="metadata", configuration=None, job_id="worker_job_001"):
    result = fixture["service"].prepare_job(3, operation, configuration, job_id=job_id)
    assert result["ok"] is True, result
    return result["job"]


def fake_success(operation, input_path, configuration, output_dir, timeout, max_frames, max_output):
    filename = "metadata.json" if operation == "metadata" else "frame_summary.json"
    target = Path(output_dir) / filename
    with target.open("x", encoding="utf-8") as stream:
        json.dump({"operation": operation, "input_name": Path(input_path).name,
                   "configuration": configuration, "limit": max_frames}, stream)
    return {"ok": True, "artifacts": [filename]}


def test_metadata_job_completes_with_valid_artifact_and_manifest_snapshots(worker_fixture):
    job = prepare(worker_fixture, job_id="metadata_worker_01")
    first_manifest = Path(job["manifest_path"])
    first_bytes = first_manifest.read_bytes()
    before = worker_fixture["file"].read_bytes()
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    result = worker.run_job(job["job_id"])
    assert result["ok"] is True
    assert result["job"]["status"] == "COMPLETED"
    assert result["artifacts"] == ["metadata.json"]
    assert first_manifest.read_bytes() == first_bytes
    manifest = json.loads(Path(result["job"]["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["status"] == manifest["final_status"] == "COMPLETED"
    assert manifest["processing_started_at"] and manifest["processing_completed_at"]
    assert manifest["output_artifacts"] == ["metadata.json"]
    assert worker_fixture["file"].read_bytes() == before


def test_frame_summary_job_completes_with_its_own_artifact(worker_fixture):
    job = prepare(worker_fixture, "frame_summary", {"interval_seconds": 2}, "frames_worker_01")
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    result = worker.run_job(job["job_id"])
    assert result["ok"] is True
    assert result["artifacts"] == ["frame_summary.json"]
    assert Path(result["job"]["output_directory"], "frame_summary.json").is_file()


def test_fixed_child_dispatch_calls_only_the_existing_metadata_function(monkeypatch, tmp_path):
    from video_analysis import metadata_analyzer

    called = []
    monkeypatch.setattr(metadata_analyzer, "analyze_video_metadata",
                        lambda path, ffprobe_path=None, timeout=30: called.append((path, ffprobe_path, timeout)) or {"status": "SUCCESS"})
    class Queue:
        value = None
        def put(self, value):
            self.value = value
    result_queue = Queue()
    _child_execute("metadata", "controlled.mp4", {"timeout_seconds": 10},
                   str(tmp_path), 20, 120, 1024, result_queue)
    assert called == [("controlled.mp4", None, 10)]
    assert result_queue.value == {"ok": True, "artifacts": ["metadata.json"]}


def test_fixed_child_dispatch_calls_existing_frame_summary_with_sample_limit(monkeypatch, tmp_path):
    import cv2
    from video_analysis import frame_analyzer

    class Capture:
        def isOpened(self): return True
        def get(self, prop):
            return 10.0 if prop == cv2.CAP_PROP_FPS else 100.0
        def release(self): pass
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    called = []
    monkeypatch.setattr(frame_analyzer, "analyze_video_frames",
                        lambda path, interval_seconds=5: called.append((path, interval_seconds)) or {"status": "SUCCESS", "frame_details": [{}]})
    class Queue:
        value = None
        def put(self, value): self.value = value
    result_queue = Queue()
    _child_execute("frame_summary", "controlled.mp4", {"interval_seconds": 2},
                   str(tmp_path), 20, 10, 1024, result_queue)
    assert called == [("controlled.mp4", 2)]
    assert result_queue.value == {"ok": True, "artifacts": ["frame_summary.json"]}


def test_frame_summary_limit_is_checked_before_sampling(monkeypatch, tmp_path):
    import cv2
    from video_analysis import frame_analyzer
    class Capture:
        def isOpened(self): return True
        def get(self, prop): return 10.0 if prop == cv2.CAP_PROP_FPS else 1000.0
        def release(self): pass
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    called = []
    monkeypatch.setattr(frame_analyzer, "analyze_video_frames", lambda *args, **kwargs: called.append(True))
    class Queue:
        value = None
        def put(self, value): self.value = value
    result_queue = Queue()
    _child_execute("frame_summary", "controlled.mp4", {"interval_seconds": 2},
                   str(tmp_path), 20, 10, 1024, result_queue)
    assert called == []
    assert result_queue.value["code"] == "FRAME_SAMPLE_LIMIT_EXCEEDED"


def test_regional_sequence_is_failed_as_unavailable_without_execution(worker_fixture):
    job = analysis_jobs.create_analysis_job(
        3, "regional_sequence", db_path=worker_fixture["db"],
        evidence_root=worker_fixture["root"], output_root=worker_fixture["output"],
        job_id="regional_worker_01", configuration={"start_seconds": 0,
            "duration_seconds": 20, "interval_seconds": 2},
    )
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    result = worker.run_job(job["job_id"])
    assert result["ok"] is False
    assert result["error"]["code"] == "OPERATION_UNAVAILABLE"
    assert result["job"]["status"] == "FAILED"


def test_missing_job_and_nonqueued_status_are_rejected(worker_fixture):
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    assert worker.run_job("not_a_real_job_001")["error"]["code"] == "JOB_NOT_FOUND"
    job = prepare(worker_fixture, job_id="cancelled_worker_01")
    assert worker.cancel_queued_job(job["job_id"])["ok"] is True
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "INVALID_JOB_STATUS"


def test_evidence_hash_mismatch_fails_job_without_changing_registered_bytes(worker_fixture):
    job = prepare(worker_fixture, job_id="mismatch_worker_01")
    worker_fixture["file"].write_bytes(b"tampered isolated bytes")
    tampered = worker_fixture["file"].read_bytes()
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "EVIDENCE_HASH_MISMATCH"
    assert result["job"]["status"] == "FAILED"
    assert worker_fixture["file"].read_bytes() == tampered


def test_missing_evidence_and_input_size_limit_fail_before_execution(worker_fixture):
    missing_job = prepare(worker_fixture, job_id="missing_worker_01")
    worker_fixture["file"].unlink()
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    result = worker.run_job(missing_job["job_id"])
    assert result["error"]["code"] == "EVIDENCE_FILE_MISSING"
    assert result["job"]["status"] == "FAILED"

    worker_fixture["file"].write_bytes(b"oversize")
    digest = hashlib.sha256(b"oversize").hexdigest()
    con = sqlite3.connect(worker_fixture["db"])
    con.execute("UPDATE evidence SET sha256_hash = ? WHERE id = 3", (digest,))
    con.commit()
    con.close()
    oversized_job = prepare(worker_fixture, job_id="oversized_worker_01")
    limited = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                             output_root=worker_fixture["output"], max_input_bytes=4,
                             process_runner=fake_success)
    result = limited.run_job(oversized_job["job_id"])
    assert result["error"]["code"] == "INPUT_SIZE_LIMIT_EXCEEDED"
    assert worker_fixture["file"].read_bytes() == b"oversize"


def test_invalid_manifest_configuration_and_output_path_are_rejected(worker_fixture):
    job = prepare(worker_fixture, job_id="invalid_manifest_01")
    Path(job["manifest_path"]).write_text("{}", encoding="utf-8")
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "INVALID_MANIFEST"

    job2 = prepare(worker_fixture, "metadata", job_id="unsafe_output_001")
    con = sqlite3.connect(worker_fixture["db"])
    con.execute("UPDATE analysis_jobs SET output_directory = ? WHERE job_id = ?",
                (str(worker_fixture["output"].parent / "escape"), job2["job_id"]))
    con.commit()
    con.close()
    result = worker.run_job(job2["job_id"])
    assert result["error"]["code"] == "UNSAFE_OUTPUT_PATH"


def test_artifact_path_traversal_is_rejected(worker_fixture):
    job = prepare(worker_fixture, job_id="artifact_traversal_01")
    outside = worker_fixture["output"].parent / "escape.txt"
    def traversal(*args):
        return {"ok": True, "artifacts": ["../escape.txt"]}
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=traversal)
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "UNSAFE_OUTPUT_PATH"
    assert not outside.exists()


def test_missing_output_directory_is_not_treated_as_success(worker_fixture):
    job = prepare(worker_fixture, job_id="missing_output_dir_01")
    import shutil
    shutil.rmtree(job["output_directory"])
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "INVALID_MANIFEST"
    assert result["job"] is None


def test_database_failure_before_claim_does_not_run_analysis(worker_fixture, monkeypatch):
    job = prepare(worker_fixture, job_id="db_failure_worker_01")
    before = worker_fixture["file"].read_bytes()
    def fail(*args, **kwargs):
        raise analysis_jobs.AnalysisJobError("DATABASE_ERROR", "isolated DB failure")
    monkeypatch.setattr(analysis_jobs, "transition_analysis_job", fail)
    called = []
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"],
                            process_runner=lambda *args: called.append(True) or fake_success(*args))
    result = worker.run_job(job["job_id"])
    assert result["ok"] is False
    assert result["error"]["code"] == "DATABASE_ERROR"
    assert called == []
    assert worker_fixture["file"].read_bytes() == before


def test_original_file_change_during_execution_prevents_completion(worker_fixture):
    job = prepare(worker_fixture, job_id="change_during_worker_01")
    def mutate_registered_file(operation, input_path, configuration, output_dir, timeout, max_frames, max_output):
        Path(input_path).write_bytes(b"mutation in isolated test only")
        (Path(output_dir) / "metadata.json").write_text("{}", encoding="utf-8")
        return {"ok": True, "artifacts": ["metadata.json"]}
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=mutate_registered_file)
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "EVIDENCE_CHANGED_DURING_ANALYSIS"
    assert result["job"]["status"] == "FAILED"


def test_output_size_and_artifact_reference_are_enforced(worker_fixture):
    job = prepare(worker_fixture, job_id="output_limit_001")
    def oversized(operation, input_path, configuration, output_dir, timeout, max_frames, max_output):
        (Path(output_dir) / "too_large.json").write_bytes(b"x" * (max_output + 1))
        return {"ok": True, "artifacts": ["too_large.json"]}
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], max_output_bytes=128,
                            process_runner=oversized)
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "OUTPUT_SIZE_LIMIT_EXCEEDED", result
    assert result["job"]["status"] == "FAILED"

    job2 = prepare(worker_fixture, job_id="missing_artifact_01")
    def no_artifact(*args): return {"ok": True, "artifacts": ["absent.json"]}
    worker2 = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                             output_root=worker_fixture["output"], process_runner=no_artifact)
    result = worker2.run_job(job2["job_id"])
    assert result["error"]["code"] == "OUTPUT_ARTIFACT_MISSING"


def test_worker_exception_marks_job_failed(worker_fixture):
    job = prepare(worker_fixture, job_id="exception_worker_01")
    def fail(*args): raise RuntimeError("fixture exception")
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fail)
    result = worker.run_job(job["job_id"])
    assert result["error"]["code"] == "WORKER_EXCEPTION"
    assert result["job"]["status"] == "FAILED"


def test_duplicate_concurrent_execution_is_rejected_by_atomic_status_claim(worker_fixture):
    job = prepare(worker_fixture, job_id="concurrent_worker_01")
    entered = threading.Event()
    release = threading.Event()
    def blocking(*args):
        entered.set()
        assert release.wait(5)
        return fake_success(*args)
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], max_concurrent_jobs=2,
                            process_runner=blocking)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker.run_job, job["job_id"])
        assert entered.wait(5)
        second = worker.run_job(job["job_id"])
        release.set()
        first_result = first.result(timeout=5)
    assert second["error"]["code"] == "JOB_ALREADY_RUNNING"
    assert first_result["ok"] is True


def test_worker_instance_enforces_configured_concurrency_limit(worker_fixture):
    first_job = prepare(worker_fixture, job_id="capacity_job_001")
    second_job = prepare(worker_fixture, job_id="capacity_job_002")
    entered = threading.Event()
    release = threading.Event()
    def blocking(*args):
        entered.set()
        assert release.wait(5)
        return fake_success(*args)
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], max_concurrent_jobs=1,
                            process_runner=blocking)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker.run_job, first_job["job_id"])
        assert entered.wait(5)
        second = worker.run_job(second_job["job_id"])
        release.set()
        assert first.result(timeout=5)["ok"] is True
    assert second["error"]["code"] == "WORKER_CAPACITY"


def _slow_child(result_queue):
    time.sleep(2)
    result_queue.put({"ok": True})


def test_isolated_process_timeout_terminates_child():
    result = _run_isolated_target(_slow_child, (), 0.1)
    assert result["ok"] is False
    assert result["code"] == "TIMEOUT"


def test_frame_sample_estimate_is_limited_independently_of_interval():
    assert estimate_frame_samples(60, 2) == 30
    assert estimate_frame_samples(240, 2) == 120
    with pytest.raises(ValueError):
        estimate_frame_samples(0, 2)


def test_queued_cancellation_and_interrupted_recovery_are_terminal(worker_fixture):
    queued = prepare(worker_fixture, job_id="cancel_job_0001")
    worker = AnalysisWorker(db_path=worker_fixture["db"], evidence_root=worker_fixture["root"],
                            output_root=worker_fixture["output"], process_runner=fake_success)
    assert worker.cancel_queued_job(queued["job_id"])["job"]["status"] == "CANCELLED"

    interrupted = prepare(worker_fixture, job_id="interrupted_job_01")
    analysis_jobs.transition_analysis_job(interrupted["job_id"], "RUNNING", db_path=worker_fixture["db"])
    assert worker.recover_interrupted_job(interrupted["job_id"])["error"]["code"] == "WORKER_STOP_CONFIRMATION_REQUIRED"
    recovered = worker.recover_interrupted_job(interrupted["job_id"], worker_stopped=True)
    assert recovered["job"]["status"] == "FAILED"
    assert recovered["error"]["code"] == "WORKER_INTERRUPTED"
    assert worker.run_job(interrupted["job_id"])["error"]["code"] == "INVALID_JOB_STATUS"


def test_worker_does_not_modify_evidence_schema_or_fixture_row(worker_fixture):
    connection = sqlite3.connect(worker_fixture["db"])
    try:
        columns = [row[1] for row in connection.execute("PRAGMA table_info(evidence)")]
        row = connection.execute("SELECT id, filename, sha256_hash FROM evidence WHERE id=3").fetchone()
    finally:
        connection.close()
    assert columns == ["id", "filename", "sha256_hash", "registered_at", "digital_signature"]
    assert row == (3, worker_fixture["file"].name, worker_fixture["hash"])
