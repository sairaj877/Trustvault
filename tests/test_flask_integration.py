import hashlib
import re
import sqlite3
import time
from pathlib import Path

import pytest
from filelock import FileLock
from werkzeug.security import generate_password_hash

import app as app_module
from database import analysis_jobs
from video_analysis import flask_routes, worker_launcher
from video_analysis.service import AnalysisService


@pytest.fixture
def web_app(monkeypatch, tmp_path):
    application = app_module.app
    values = {
        "TESTING": True,
        "SECRET_KEY": "test-only-secret-value-with-at-least-32-bytes",
        "ADMIN_USERNAME": "test-admin",
        "ADMIN_PASSWORD_HASH": generate_password_hash("test-only-password", method="scrypt"),
        "SESSION_COOKIE_SECURE": False,
        "ANALYSIS_DB_PATH": str(tmp_path / "web.sqlite"),
        "ANALYSIS_EVIDENCE_ROOT": str(tmp_path / "uploads"),
        "ANALYSIS_OUTPUT_ROOT": str(tmp_path / "analysis-output"),
        "REPORT_FOLDER": str(tmp_path / "reports"),
    }
    for key, value in values.items():
        monkeypatch.setitem(application.config, key, value)
    return application, application.test_client(), tmp_path


def csrf_from_response(response):
    match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
    assert match, response.data[:500]
    return match.group(1).decode("ascii")


def authenticate(client, token="test-csrf-token"):
    with client.session_transaction() as session:
        session["admin_authenticated"] = True
        session["_csrf_token"] = token
    return token


def create_isolated_evidence(tmp_path, db_path):
    root = tmp_path / "uploads"
    root.mkdir(exist_ok=True)
    evidence_file = root / "registered.mp4"
    evidence_file.write_bytes(b"synthetic fixture bytes, not a project video")
    digest = hashlib.sha256(evidence_file.read_bytes()).hexdigest()
    connection = sqlite3.connect(db_path)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS evidence (
            id INTEGER PRIMARY KEY, filename TEXT NOT NULL, sha256_hash TEXT NOT NULL,
            registered_at TEXT DEFAULT CURRENT_TIMESTAMP, digital_signature TEXT
        )
    """)
    connection.execute("INSERT OR IGNORE INTO evidence (id, filename, sha256_hash) VALUES (1, ?, ?)",
                       (evidence_file.name, digest))
    connection.commit()
    connection.close()
    analysis_jobs.initialize_analysis_jobs(db_path)
    return root, evidence_file, digest


def test_login_success_failure_logout_and_cookie_settings(web_app):
    application, client, _ = web_app
    page = client.get("/login")
    token = csrf_from_response(page)
    assert client.post("/login", data={"csrf_token": token, "username": "wrong",
                                       "password": "wrong"}).status_code == 401

    page = client.get("/login")
    token = csrf_from_response(page)
    response = client.post("/login", data={"csrf_token": token, "username": "test-admin",
                                           "password": "test-only-password"})
    assert response.status_code == 303
    cookie = response.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie
    assert application.config["SESSION_COOKIE_HTTPONLY"] is True
    assert application.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    with client.session_transaction() as session:
        assert session["admin_authenticated"] is True
        token = session["_csrf_token"]
    assert client.post("/logout", data={"csrf_token": "wrong"}).status_code == 400
    assert client.post("/logout", data={"csrf_token": token}).status_code == 303
    with client.session_transaction() as session:
        assert not session


def test_session_cookie_uses_secure_flag_when_enabled(web_app):
    application, client, _ = web_app
    application.config["SESSION_COOKIE_SECURE"] = True
    page = client.get("/login", base_url="https://localhost")
    token = csrf_from_response(page)
    response = client.post("/login", base_url="https://localhost", data={
        "csrf_token": token, "username": "test-admin", "password": "test-only-password",
    })
    assert response.status_code == 303
    assert "Secure" in response.headers["Set-Cookie"]


def test_missing_auth_configuration_fails_closed(web_app, monkeypatch):
    application, client, _ = web_app
    monkeypatch.setitem(application.config, "SECRET_KEY", None)
    assert client.get("/").status_code == 503
    assert client.get("/login").status_code == 503


@pytest.mark.parametrize("path", [
    "/", "/evidence", "/audit", "/analyze-media", "/analysis/",
    "/verify/1", "/analysis/jobs/abcdefgh/status", "/reports/private.pdf",
    "/analysis/jobs/abcdefgh/artifacts/metadata.json",
])
def test_sensitive_get_routes_require_admin(path, web_app):
    _, client, _ = web_app
    response = client.get(path)
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_sensitive_post_routes_require_admin_and_csrf(web_app):
    _, client, _ = web_app
    assert client.post("/upload").status_code == 400  # CSRF is checked before auth.
    token = "anonymous-csrf-token"
    with client.session_transaction() as session:
        session["_csrf_token"] = token
    response = client.post("/upload", data={"csrf_token": token})
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]
    assert client.post("/logout", data={"csrf_token": token}).status_code == 302


def test_existing_evidence_listing_remains_available_to_authenticated_admin(web_app, monkeypatch):
    _, client, _ = web_app
    monkeypatch.setattr(app_module, "get_evidence_records", lambda: [(7, "fixture.mp4", "a" * 64, "2026-01-01")])
    authenticate(client)
    response = client.get("/evidence")
    assert response.status_code == 200
    assert b"fixture.mp4" in response.data and b"TRUSTVAULT Evidence Records" in response.data


def test_csrf_rejects_missing_and_accepts_valid_token_for_audit(web_app, monkeypatch):
    _, client, _ = web_app
    monkeypatch.setattr(app_module, "verify_audit_chain", lambda: True)
    monkeypatch.setattr(app_module, "verify_audit_checkpoint", lambda: True)
    monkeypatch.setattr(app_module, "get_audit_logs", lambda: [])
    token = authenticate(client)
    assert client.post("/audit", data={}).status_code == 400
    accepted = client.post("/audit", data={"csrf_token": token})
    assert accepted.status_code == 200


def test_analysis_dashboard_and_submission_use_only_validated_service(web_app, monkeypatch):
    application, client, tmp_path = web_app
    root, _, _ = create_isolated_evidence(tmp_path, application.config["ANALYSIS_DB_PATH"])
    token = authenticate(client)
    monkeypatch.setattr(flask_routes, "launch_job", lambda *args, **kwargs: {"ok": True, "pid": 54321})

    page = client.get("/analysis/")
    assert page.status_code == 200
    assert b"Metadata extraction" in page.data and b"Regional sequence" in page.data and b"unavailable" in page.data
    submission = "submission_job_0001"
    response = client.post("/analysis/jobs", data={
        "csrf_token": token, "submission_id": submission, "evidence_id": "1", "operation": "metadata",
    })
    assert response.status_code == 303
    connection = sqlite3.connect(application.config["ANALYSIS_DB_PATH"])
    try:
        rows = connection.execute("SELECT job_id, evidence_id, operation, status FROM analysis_jobs").fetchall()
    finally:
        connection.close()
    assert rows == [(submission, 1, "metadata", "QUEUED")]
    assert (root / "registered.mp4").read_bytes() == b"synthetic fixture bytes, not a project video"

    # Repeating the same browser submission is idempotent and does not add a row.
    response = client.post("/analysis/jobs", data={
        "csrf_token": token, "submission_id": submission, "evidence_id": "1", "operation": "metadata",
    })
    assert response.status_code == 302
    connection = sqlite3.connect(application.config["ANALYSIS_DB_PATH"])
    try:
        assert connection.execute("SELECT COUNT(*) FROM analysis_jobs").fetchone()[0] == 1
    finally:
        connection.close()


def test_analysis_rejects_invalid_evidence_and_unavailable_regional_operation(web_app, tmp_path):
    application, client, _ = web_app
    create_isolated_evidence(tmp_path, application.config["ANALYSIS_DB_PATH"])
    token = authenticate(client)
    for evidence_id, operation, job_id in [
        ("999", "metadata", "invalid_evidence_job"),
        ("1", "regional_sequence", "regional_job_001"),
        ("1", "shell", "invalid_operation_job"),
    ]:
        response = client.post("/analysis/jobs", data={
            "csrf_token": token, "submission_id": job_id,
            "evidence_id": evidence_id, "operation": operation,
        })
        assert response.status_code == 400
    connection = sqlite3.connect(application.config["ANALYSIS_DB_PATH"])
    try:
        assert connection.execute("SELECT COUNT(*) FROM analysis_jobs").fetchone()[0] == 0
    finally:
        connection.close()


def test_worker_launch_failure_leaves_job_queued(web_app, monkeypatch, tmp_path):
    application, client, _ = web_app
    create_isolated_evidence(tmp_path, application.config["ANALYSIS_DB_PATH"])
    token = authenticate(client)
    monkeypatch.setattr(flask_routes, "launch_job", lambda *args, **kwargs: {
        "ok": False, "code": "WORKER_LAUNCH_FAILED", "message": "internal detail excluded"
    })
    response = client.post("/analysis/jobs", data={
        "csrf_token": token, "submission_id": "launch_failure_001", "evidence_id": "1", "operation": "metadata",
    })
    assert response.status_code == 303
    row = analysis_jobs.get_analysis_job("launch_failure_001", db_path=application.config["ANALYSIS_DB_PATH"])
    assert row["status"] == "QUEUED"
    page = client.get("/analysis/jobs/launch_failure_001")
    assert b"remains queued" in page.data
    assert b"internal detail excluded" not in page.data


def completed_job(application, tmp_path, name="artifact_job_001", artifact_name="metadata.json"):
    root, _, _ = create_isolated_evidence(tmp_path, application.config["ANALYSIS_DB_PATH"])
    service = AnalysisService(db_path=application.config["ANALYSIS_DB_PATH"],
                              evidence_root=root, output_root=application.config["ANALYSIS_OUTPUT_ROOT"])
    result = service.prepare_job(1, "metadata", job_id=name)
    assert result["ok"]
    row = analysis_jobs.transition_analysis_job(name, "RUNNING", db_path=application.config["ANALYSIS_DB_PATH"])
    target = Path(row["output_directory"]) / artifact_name
    target.write_text("synthetic artifact", encoding="utf-8")
    row = analysis_jobs.transition_analysis_job(name, "COMPLETED", db_path=application.config["ANALYSIS_DB_PATH"],
                                                output_artifacts=[artifact_name])
    return row, target


def test_job_status_and_approved_artifact_download(web_app):
    application, client, tmp_path = web_app
    row, artifact = completed_job(application, tmp_path)
    authenticate(client)
    status = client.get("/analysis/jobs/artifact_job_001/status")
    assert status.status_code == 200
    assert status.json["status"] == "COMPLETED"
    assert "output_directory" not in status.json
    downloaded = client.get("/analysis/jobs/artifact_job_001/artifacts/metadata.json")
    assert downloaded.status_code == 200
    assert downloaded.data == artifact.read_bytes()
    assert client.get("/analysis/jobs/artifact_job_001/artifacts/..%2F..%2Ftrustvault.db").status_code == 404


def test_missing_artifact_and_symlink_artifact_are_rejected(web_app, monkeypatch):
    application, client, tmp_path = web_app
    _, target = completed_job(application, tmp_path, "artifact_missing_01", "missing.json")
    authenticate(client)
    target.unlink()
    assert client.get("/analysis/jobs/artifact_missing_01/artifacts/missing.json").status_code == 404

    row, link = completed_job(application, tmp_path, "artifact_symlink_01", "linked.json")
    real_is_symlink = Path.is_symlink
    def simulated_symlink(path):
        return path == link or real_is_symlink(path)
    monkeypatch.setattr(Path, "is_symlink", simulated_symlink)
    assert client.get("/analysis/jobs/artifact_symlink_01/artifacts/linked.json").status_code == 404


def test_existing_upload_keeps_registered_file_when_audit_write_fails(web_app, monkeypatch, tmp_path):
    application, client, _ = web_app
    upload_root = tmp_path / "upload-route"
    upload_root.mkdir()
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", str(upload_root))
    monkeypatch.setattr(app_module, "register_evidence", lambda path: 44)
    monkeypatch.setattr(app_module, "calculate_sha256", lambda path: "a" * 64)
    monkeypatch.setattr(app_module, "log_activity", lambda *args: (_ for _ in ()).throw(OSError("isolated failure")))
    token = authenticate(client)
    response = client.post("/upload", data={
        "csrf_token": token,
        "video": (pytest.importorskip("io").BytesIO(b"isolated upload bytes"), "test.mp4"),
    }, content_type="multipart/form-data")
    assert response.status_code == 503
    retained = list(upload_root.glob("*.mp4"))
    assert len(retained) == 1 and retained[0].read_bytes() == b"isolated upload bytes"
    assert b"registered and retained" in response.data


def test_existing_upload_success_keeps_registered_original(web_app, monkeypatch, tmp_path):
    _, client, _ = web_app
    upload_root = tmp_path / "upload-success"
    upload_root.mkdir()
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", str(upload_root))
    monkeypatch.setattr(app_module, "register_evidence", lambda path: 45)
    monkeypatch.setattr(app_module, "calculate_sha256", lambda path: "b" * 64)
    monkeypatch.setattr(app_module, "log_activity", lambda *args: None)
    token = authenticate(client)
    response = client.post("/upload", data={
        "csrf_token": token,
        "video": (pytest.importorskip("io").BytesIO(b"isolated successful upload"), "safe.mp4"),
    }, content_type="multipart/form-data")
    assert response.status_code == 200 and b"EVIDENCE REGISTERED SUCCESSFULLY" in response.data
    saved = list(upload_root.glob("*.mp4"))
    assert len(saved) == 1 and saved[0].read_bytes() == b"isolated successful upload"


def test_existing_verification_route_and_form_csrf_remain_available(web_app, monkeypatch, tmp_path):
    application, client, _ = web_app
    report_root = tmp_path / "reports"
    report_root.mkdir()
    monkeypatch.setitem(application.config, "REPORT_FOLDER", str(report_root))
    monkeypatch.setattr(app_module, "verify_evidence_detailed", lambda evidence_id, path: {
        "verification_status": "INTEGRITY VERIFIED", "signature_status": "VERIFIED", "integrity_status": "MATCH",
    })
    monkeypatch.setattr(app_module, "log_activity", lambda *args: None)
    monkeypatch.setattr(app_module, "get_audit_security_status", lambda: ("VERIFIED", "VERIFIED"))
    monkeypatch.setattr(app_module, "generate_verification_report", lambda data: report_root / "isolated.pdf")
    token = authenticate(client)
    form = client.get("/verify/1")
    assert form.status_code == 200 and b"csrf_token" in form.data
    response = client.post("/verify/1", data={
        "csrf_token": token,
        "video": (pytest.importorskip("io").BytesIO(b"verification fixture"), "verify.mp4"),
    }, content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"INTEGRITY VERIFIED" in response.data


def test_existing_pdf_report_download_is_authenticated_and_path_safe(web_app):
    application, client, tmp_path = web_app
    report_root = Path(application.config["REPORT_FOLDER"])
    report_root.mkdir()
    report = report_root / "report.pdf"
    report.write_bytes(b"isolated report")
    authenticate(client)
    assert client.get("/reports/report.pdf").data == b"isolated report"
    assert client.get("/reports/../trustvault.db").status_code in {404, 400}


def test_worker_launcher_rejects_invalid_id_busy_lock_and_spawn_failure(monkeypatch, tmp_path):
    output = tmp_path / "worker-root"
    assert worker_launcher.launch_job("../bad", output_root=output)["code"] == "INVALID_JOB_ID"
    output.mkdir()
    lock = FileLock(str(output / ".worker.lock"), timeout=0)
    lock.acquire()
    try:
        assert worker_launcher.launch_job("valid_worker_job", output_root=output)["code"] == "WORKER_BUSY"
    finally:
        lock.release()

    monkeypatch.setattr(worker_launcher.subprocess, "Popen", lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))
    result = worker_launcher.launch_job("valid_worker_job", output_root=output)
    assert result["ok"] is False and result["code"] == "WORKER_LAUNCH_FAILED"


def test_worker_launcher_runs_outside_flask_and_updates_only_isolated_job(tmp_path):
    db_path = tmp_path / "launcher.sqlite"
    root, evidence_file, digest = create_isolated_evidence(tmp_path, db_path)
    output = tmp_path / "launcher-output"
    row = analysis_jobs.create_analysis_job(
        1, "regional_sequence", db_path=db_path, evidence_root=root,
        output_root=output, job_id="cli_worker_job01",
        configuration={"start_seconds": 0, "duration_seconds": 4, "interval_seconds": 1},
    )
    original_bytes = evidence_file.read_bytes()
    launched = worker_launcher.launch_job(
        row["job_id"], db_path=db_path, evidence_root=root, output_root=output,
    )
    assert launched["ok"] is True
    deadline = time.monotonic() + 8
    current = row
    while time.monotonic() < deadline:
        current = analysis_jobs.get_analysis_job(row["job_id"], db_path=db_path)
        if current["status"] in {"FAILED", "COMPLETED"}:
            break
        time.sleep(0.05)
    assert current["status"] == "FAILED"
    assert current["error_code"] == "OPERATION_UNAVAILABLE"
    assert evidence_file.read_bytes() == original_bytes
    assert current["input_sha256"] == digest
    assert not (output / ".worker.launch").exists()
