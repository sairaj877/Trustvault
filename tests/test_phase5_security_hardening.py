import hashlib
import multiprocessing
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from filelock import FileLock
from werkzeug.security import generate_password_hash

import app as app_module
from database import analysis_jobs
from database import database as database_module
from integrity import verification as integrity_verification
from reports import report_generator
from security import digital_signature
from video_analysis.service import AnalysisService
from video_analysis.worker import AnalysisWorker
from video_analysis.worker_launcher import launch_job


def _write_test_keypair(directory):
    key = Ed25519PrivateKey.generate()  # Temporary isolated test key only.
    private_path = directory / "test_private.pem"
    public_path = directory / "test_public.pem"
    private_path.write_bytes(key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ))
    public_path.write_bytes(key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ))
    return private_path, public_path


@pytest.fixture
def isolated_evidence(tmp_path):
    db_path = tmp_path / "isolated.sqlite"
    evidence_root = tmp_path / "uploads"
    output_root = tmp_path / "jobs"
    evidence_root.mkdir()
    evidence_file = evidence_root / "clip.mp4"
    evidence_file.write_bytes(b"synthetic test media bytes")
    digest = hashlib.sha256(evidence_file.read_bytes()).hexdigest()
    connection = sqlite3.connect(db_path)
    connection.execute("""
        CREATE TABLE evidence (
            id INTEGER PRIMARY KEY, filename TEXT NOT NULL, sha256_hash TEXT NOT NULL,
            registered_at TEXT DEFAULT CURRENT_TIMESTAMP, digital_signature TEXT
        )
    """)
    connection.execute("INSERT INTO evidence (id, filename, sha256_hash) VALUES (1, ?, ?)",
                       (evidence_file.name, digest))
    connection.commit()
    connection.close()
    analysis_jobs.initialize_analysis_jobs(db_path)
    return {"db": db_path, "root": evidence_root, "output": output_root,
            "file": evidence_file, "hash": digest}


def _hold_worker_lock(lock_path, marker_path, release_event):
    with FileLock(str(lock_path), timeout=10):
        Path(marker_path).write_text("locked", encoding="ascii")
        release_event.wait(timeout=20)


def _mark_running_and_wait(db_path, job_id, output_root, marker_path, stop_marker_path):
    from database import analysis_jobs as child_jobs
    with FileLock(str(Path(output_root) / ".worker.lock"), timeout=10):
        child_jobs.transition_analysis_job(job_id, "RUNNING", db_path=db_path)
        Path(marker_path).write_text("running", encoding="ascii")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not Path(stop_marker_path).exists():
            time.sleep(0.05)


def test_recovery_refuses_active_worker_then_fails_orphan_without_retry(isolated_evidence, tmp_path):
    fixture = isolated_evidence
    service = AnalysisService(db_path=fixture["db"], evidence_root=fixture["root"], output_root=fixture["output"])
    row = service.prepare_job(1, "metadata", job_id="crashed_worker_001")["job"]
    marker = tmp_path / "running-marker"
    stop_marker = tmp_path / "stop-running-marker"
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_mark_running_and_wait,
                              args=(str(fixture["db"]), row["job_id"], str(fixture["output"]),
                                    str(marker), str(stop_marker)))
    process.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.05)
        assert marker.exists()
        worker = AnalysisWorker(db_path=fixture["db"], evidence_root=fixture["root"],
                                output_root=fixture["output"])
        active = worker.recover_interrupted_job(row["job_id"], worker_stopped=True)
        assert active["error"]["code"] == "WORKER_STILL_ACTIVE"
        process.terminate()  # Simulate process crash; OS releases its file lock.
        process.join(timeout=5)
        assert not process.is_alive()
        recovered = worker.recover_interrupted_job(row["job_id"], worker_stopped=True)
        assert recovered["job"]["status"] == "FAILED"
        assert recovered["error"]["code"] == "WORKER_INTERRUPTED"
        assert worker.run_job(row["job_id"])["error"]["code"] == "INVALID_JOB_STATUS"
        assert fixture["file"].read_bytes() == b"synthetic test media bytes"
    finally:
        stop_marker.write_text("stop", encoding="ascii")
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


def test_different_job_launches_are_blocked_across_processes(isolated_evidence, tmp_path):
    fixture = isolated_evidence
    service = AnalysisService(db_path=fixture["db"], evidence_root=fixture["root"], output_root=fixture["output"])
    first = service.prepare_job(1, "metadata", job_id="different_job_001")["job"]
    second = service.prepare_job(1, "metadata", job_id="different_job_002")["job"]
    fixture["output"].mkdir(exist_ok=True)
    marker = tmp_path / "lock-ready"
    context = multiprocessing.get_context("spawn")
    release = context.Event()
    process = context.Process(target=_hold_worker_lock,
                              args=(str(fixture["output"] / ".worker.lock"), str(marker), release))
    process.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.05)
        assert marker.exists()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(
                lambda job: launch_job(job["job_id"], db_path=fixture["db"],
                                       evidence_root=fixture["root"], output_root=fixture["output"]),
                (first, second),
            ))
        assert [result["code"] for result in results] == ["WORKER_BUSY", "WORKER_BUSY"]
    finally:
        release.set()
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


def test_duplicate_launch_reservation_blocks_another_start(tmp_path):
    output_root = tmp_path / "output"
    output_root.mkdir()
    reservation = output_root / ".worker.launch"
    reservation.write_text("isolated reservation", encoding="ascii")
    result = launch_job("second_worker_job", output_root=output_root)
    assert result["ok"] is False and result["code"] == "WORKER_BUSY"
    assert reservation.read_text(encoding="ascii") == "isolated reservation"


def test_launcher_releases_lock_after_worker_finishes(isolated_evidence):
    fixture = isolated_evidence
    job = analysis_jobs.create_analysis_job(
        1, "regional_sequence", db_path=fixture["db"], evidence_root=fixture["root"],
        output_root=fixture["output"], job_id="lock_cleanup_job01",
        configuration={"start_seconds": 0, "duration_seconds": 4, "interval_seconds": 1},
    )
    launched = launch_job(job["job_id"], db_path=fixture["db"], evidence_root=fixture["root"],
                          output_root=fixture["output"])
    assert launched["ok"] is True
    deadline = time.monotonic() + 8
    current = job
    while time.monotonic() < deadline:
        current = analysis_jobs.get_analysis_job(job["job_id"], db_path=fixture["db"])
        if current["status"] == "FAILED":
            break
        time.sleep(0.05)
    assert current["status"] == "FAILED"
    assert not (fixture["output"] / ".worker.launch").exists()
    lock = FileLock(str(fixture["output"] / ".worker.lock"), timeout=0)
    lock.acquire(timeout=0)
    lock.release()


def test_worker_rejects_unexpected_artifacts_and_manifest_links(isolated_evidence, tmp_path):
    fixture = isolated_evidence
    service = AnalysisService(db_path=fixture["db"], evidence_root=fixture["root"], output_root=fixture["output"])
    row = service.prepare_job(1, "metadata", job_id="unexpected_output_01")["job"]

    def extra_file(operation, input_path, configuration, output_dir, timeout, frames, output_bytes):
        Path(output_dir, "metadata.json").write_text("{}", encoding="utf-8")
        Path(output_dir, "unexpected.txt").write_text("not an approved artifact", encoding="utf-8")
        return {"ok": True, "artifacts": ["metadata.json"]}

    worker = AnalysisWorker(db_path=fixture["db"], evidence_root=fixture["root"],
                            output_root=fixture["output"], process_runner=extra_file)
    result = worker.run_job(row["job_id"])
    assert result["error"]["code"] == "UNEXPECTED_OUTPUT_FILE"
    assert result["job"]["status"] == "FAILED"

    link_job = service.prepare_job(1, "metadata", job_id="manifest_link_job01")["job"]
    manifest = Path(link_job["manifest_path"])
    outside_manifest = tmp_path / "outside-manifest.json"
    outside_manifest.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
    manifest.unlink()
    try:
        manifest.symlink_to(outside_manifest)
    except (OSError, NotImplementedError):
        pytest.skip("This Windows environment does not permit real symbolic links.")
    linked = worker.run_job(link_job["job_id"])
    assert linked["error"]["code"] == "UNSAFE_OUTPUT_PATH"


def test_isolated_sha256_ed25519_registration_and_verification(tmp_path, monkeypatch):
    db_path = tmp_path / "evidence.sqlite"
    monkeypatch.setattr(database_module, "DB_NAME", str(db_path))
    private_path, public_path = _write_test_keypair(tmp_path)
    monkeypatch.setattr(digital_signature, "PRIVATE_KEY_FILE", str(private_path))
    monkeypatch.setattr(digital_signature, "PUBLIC_KEY_FILE", str(public_path))
    evidence = tmp_path / "registered_clip.mp4"
    evidence.write_bytes(b"isolated bytes to sign and hash")
    evidence_id = integrity_verification.register_evidence(str(evidence))
    valid = integrity_verification.verify_evidence_detailed(evidence_id, str(evidence))
    assert valid["signature_status"] == "VALID"
    assert valid["integrity_status"] == "VERIFIED"
    altered = tmp_path / "altered_clip.mp4"
    altered.write_bytes(b"different isolated bytes")
    mismatch = integrity_verification.verify_evidence_detailed(evidence_id, str(altered))
    assert mismatch["signature_status"] == "VALID"
    assert mismatch["integrity_status"] == "MISMATCH"


def test_committed_registration_survives_audit_failure_with_isolated_key_and_db(
        tmp_path, monkeypatch):
    db_path = tmp_path / "upload-flow.sqlite"
    monkeypatch.setattr(database_module, "DB_NAME", str(db_path))
    private_path, public_path = _write_test_keypair(tmp_path)
    monkeypatch.setattr(digital_signature, "PRIVATE_KEY_FILE", str(private_path))
    monkeypatch.setattr(digital_signature, "PUBLIC_KEY_FILE", str(public_path))
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", str(upload_root))
    monkeypatch.setattr(app_module, "log_activity", lambda *args: (_ for _ in ()).throw(OSError("fixture audit failure")))
    application = app_module.app
    monkeypatch.setitem(application.config, "TESTING", True)
    monkeypatch.setitem(application.config, "SECRET_KEY", "isolated-step6-secret-is-at-least-32-bytes")
    monkeypatch.setitem(application.config, "ADMIN_USERNAME", "isolated-admin")
    monkeypatch.setitem(application.config, "ADMIN_PASSWORD_HASH", generate_password_hash("isolated-password"))
    client = application.test_client()
    with client.session_transaction() as session:
        session["admin_authenticated"] = True
        session["_csrf_token"] = "isolated-csrf"
    response = client.post("/upload", data={
        "csrf_token": "isolated-csrf",
        "video": (pytest.importorskip("io").BytesIO(b"committed signed upload"), "signed.mp4"),
    }, content_type="multipart/form-data")
    assert response.status_code == 503
    rows = sqlite3.connect(db_path).execute(
        "SELECT id, filename, sha256_hash, digital_signature FROM evidence"
    ).fetchall()
    assert len(rows) == 1
    evidence_id, filename, digest, signature = rows[0]
    retained = upload_root / filename
    assert retained.is_file() and hashlib.sha256(retained.read_bytes()).hexdigest() == digest
    assert digital_signature.verify_signature(
        {"evidence_id": evidence_id, "filename": filename, "sha256_hash": digest}, signature
    )


def test_unregistered_upload_is_retained_and_identifiable_in_isolated_database(tmp_path, monkeypatch):
    db_path = tmp_path / "unregistered.sqlite"
    monkeypatch.setattr(database_module, "DB_NAME", str(db_path))
    monkeypatch.setattr(integrity_verification, "sign_record",
                        lambda record: (_ for _ in ()).throw(OSError("isolated signing failure")))
    upload_root = tmp_path / "unregistered-uploads"
    upload_root.mkdir()
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", str(upload_root))
    application = app_module.app
    monkeypatch.setitem(application.config, "TESTING", True)
    monkeypatch.setitem(application.config, "SECRET_KEY", "isolated-step6-secret-is-at-least-32-bytes")
    monkeypatch.setitem(application.config, "ADMIN_USERNAME", "isolated-admin")
    monkeypatch.setitem(application.config, "ADMIN_PASSWORD_HASH", generate_password_hash("isolated-password"))
    client = application.test_client()
    with client.session_transaction() as session:
        session["admin_authenticated"] = True
        session["_csrf_token"] = "isolated-csrf"
    response = client.post("/upload", data={
        "csrf_token": "isolated-csrf",
        "video": (pytest.importorskip("io").BytesIO(b"unregistered retained upload"), "pending.mp4"),
    }, content_type="multipart/form-data")
    assert response.status_code == 503
    retained = list(upload_root.glob("*.mp4"))
    assert len(retained) == 1
    connection = sqlite3.connect(db_path)
    try:
        registered_names = {row[0] for row in connection.execute("SELECT filename FROM evidence")}
    finally:
        connection.close()
    assert retained[0].name not in registered_names


def test_pdf_report_generation_uses_only_temporary_output(tmp_path, monkeypatch):
    output = tmp_path / "reports"
    output.mkdir()
    monkeypatch.setattr(report_generator, "REPORT_FOLDER", str(output))
    report_path = report_generator.generate_verification_report({
        "evidence_id": 5, "registered_filename": "synthetic.mp4", "submitted_filename": "synthetic.mp4",
        "verification_status": "INTEGRITY VERIFIED", "registered_hash": "a" * 64,
        "submitted_hash": "a" * 64, "signature_status": "VALID", "integrity_status": "VERIFIED",
        "audit_chain_status": "VERIFIED", "checkpoint_status": "VERIFIED",
    })
    report = Path(report_path)
    assert report.parent == output and report.is_file()
    assert report.read_bytes().startswith(b"%PDF-")


def test_authenticated_session_expires_and_hash_is_not_rendered(tmp_path, monkeypatch):
    application = app_module.app
    monkeypatch.setitem(application.config, "TESTING", True)
    monkeypatch.setitem(application.config, "SECRET_KEY", "isolated-step6-secret-is-at-least-32-bytes")
    monkeypatch.setitem(application.config, "ADMIN_USERNAME", "isolated-admin")
    password_hash = generate_password_hash("isolated-password")
    monkeypatch.setitem(application.config, "ADMIN_PASSWORD_HASH", password_hash)
    monkeypatch.setitem(application.config, "SESSION_COOKIE_SECURE", False)
    monkeypatch.setitem(application.config, "PERMANENT_SESSION_LIFETIME", timedelta(seconds=1))
    monkeypatch.setitem(application.config, "SESSION_REFRESH_EACH_REQUEST", False)
    client = application.test_client()
    page = client.get("/login")
    assert password_hash.encode() not in page.data
    response = client.post("/login", data={
        "csrf_token": re_search_csrf(page.data), "username": "isolated-admin", "password": "isolated-password",
    })
    assert response.status_code == 303
    time.sleep(1.2)
    assert client.get("/").status_code == 302


def test_report_route_rejects_attempts_to_reach_protected_project_files(tmp_path, monkeypatch):
    application = app_module.app
    monkeypatch.setitem(application.config, "TESTING", True)
    monkeypatch.setitem(application.config, "SECRET_KEY", "isolated-step6-secret-is-at-least-32-bytes")
    monkeypatch.setitem(application.config, "ADMIN_USERNAME", "isolated-admin")
    monkeypatch.setitem(application.config, "ADMIN_PASSWORD_HASH", generate_password_hash("isolated-password"))
    monkeypatch.setitem(application.config, "REPORT_FOLDER", str(tmp_path / "reports"))
    client = application.test_client()
    with client.session_transaction() as session:
        session["admin_authenticated"] = True
        session["_csrf_token"] = "isolated-csrf"
    protected = [
        "../../keys/private_key.pem", "../../keys/public_key.pem", "../../trustvault.db",
        "../../database/audit_log.json", "../../database/audit_checkpoint.json",
    ]
    for path in protected:
        response = client.get("/reports/" + path)
        assert response.status_code in {400, 404}
        assert b"PRIVATE KEY" not in response.data and b"record_hash" not in response.data


def re_search_csrf(page_bytes):
    import re
    match = re.search(rb'name="csrf_token" value="([^"]+)"', page_bytes)
    assert match
    return match.group(1).decode("ascii")
