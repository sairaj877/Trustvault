
import os
import sys
import uuid
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    render_template_string,
    send_from_directory,
    redirect,
    url_for,
    session,
)

from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash

from security.audit_checkpoint import verify_audit_checkpoint

from integrity.verification import (
    register_evidence,
    verify_evidence_detailed
)

from integrity.hashing import calculate_sha256

from database.database import (
    get_connection,
    initialize_database
)

from database.audit import (
    log_activity,
    get_audit_logs,
    verify_audit_chain
)

from reports.report_generator import generate_verification_report
from database import analysis_jobs
from video_analysis.flask_routes import analysis_blueprint


# =====================================
# FLASK CONFIGURATION
# =====================================

app = Flask(__name__)

app.config.update(
    SECRET_KEY=os.environ.get("TRUSTVAULT_SECRET_KEY"),
    ADMIN_USERNAME=os.environ.get("TRUSTVAULT_ADMIN_USERNAME"),
    ADMIN_PASSWORD_HASH=os.environ.get("TRUSTVAULT_ADMIN_PASSWORD_HASH"),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("TRUSTVAULT_COOKIE_SECURE", "true").strip().lower() not in {"0", "false", "no"},
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
    SESSION_REFRESH_EACH_REQUEST=True,
    ANALYSIS_DB_PATH=os.environ.get("TRUSTVAULT_ANALYSIS_DB", str(analysis_jobs.DEFAULT_DB_PATH)),
    ANALYSIS_EVIDENCE_ROOT=os.environ.get("TRUSTVAULT_EVIDENCE_ROOT", str(analysis_jobs.DEFAULT_EVIDENCE_ROOT)),
    ANALYSIS_OUTPUT_ROOT=os.environ.get("TRUSTVAULT_ANALYSIS_OUTPUT_ROOT", str(analysis_jobs.DEFAULT_OUTPUT_ROOT)),
)


def _auth_configuration_ready():
    secret = app.config.get("SECRET_KEY")
    username = app.config.get("ADMIN_USERNAME")
    password_hash = app.config.get("ADMIN_PASSWORD_HASH")
    return (isinstance(secret, str) and len(secret.encode("utf-8")) >= 32
            and isinstance(username, str) and bool(username.strip())
            and isinstance(password_hash, str) and password_hash.startswith(("scrypt:", "pbkdf2:")))


@app.before_request
def enforce_admin_authentication_and_csrf():
    if request.endpoint == "static":
        return None
    if not _auth_configuration_ready():
        return "TRUSTVAULT authentication is unavailable. Configure the required administrator environment variables.", 503

    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    if request.method not in {"GET", "HEAD", "OPTIONS", "TRACE"}:
        supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
        if not isinstance(supplied, str) or not hmac.compare_digest(token, supplied):
            return "Invalid or missing CSRF token.", 400

    if request.endpoint == "admin_login":
        return None
    if not session.get("admin_authenticated"):
        next_path = request.full_path if request.query_string else request.path
        return redirect(url_for("admin_login", next=next_path))
    authenticated_at = session.get("admin_authenticated_at")
    now = datetime.now(timezone.utc)
    lifetime = app.config.get("PERMANENT_SESSION_LIFETIME")
    if not isinstance(lifetime, timedelta) or lifetime.total_seconds() <= 0:
        lifetime = timedelta(minutes=30)
    try:
        authenticated_at_value = datetime.fromisoformat(authenticated_at) if authenticated_at else None
        if authenticated_at_value is not None and authenticated_at_value.tzinfo is None:
            authenticated_at_value = authenticated_at_value.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        authenticated_at_value = None
    if authenticated_at_value is None:
        authenticated_at_value = now
        session["admin_authenticated_at"] = now.isoformat()
    if now - authenticated_at_value > lifetime:
        session.clear()
        next_path = request.full_path if request.query_string else request.path
        return redirect(url_for("admin_login", next=next_path))
    if app.config.get("SESSION_REFRESH_EACH_REQUEST", True):
        session["admin_authenticated_at"] = now.isoformat()
    return None


@app.context_processor
def inject_csrf_token():
    if _auth_configuration_ready():
        token = session.get("_csrf_token") or secrets.token_urlsafe(32)
        session["_csrf_token"] = token
        return {"csrf_token": token}
    return {"csrf_token": ""}


@app.route("/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "GET":
        if session.get("admin_authenticated"):
            return redirect(url_for("dashboard"))
        return render_template("admin_login.html", error=None)
    submitted_user = request.form.get("username", "")
    submitted_password = request.form.get("password", "")
    configured_user = app.config["ADMIN_USERNAME"]
    user_matches = hmac.compare_digest(submitted_user.encode("utf-8"), configured_user.encode("utf-8"))
    try:
        password_matches = check_password_hash(app.config["ADMIN_PASSWORD_HASH"], submitted_password)
    except (TypeError, ValueError):
        password_matches = False
    if not (user_matches and password_matches):
        return render_template("admin_login.html", error="Sign-in failed. Check the credentials and try again."), 401
    session.clear()
    session.permanent = True
    session["admin_authenticated"] = True
    session["admin_authenticated_at"] = datetime.now(timezone.utc).isoformat()
    session["_csrf_token"] = secrets.token_urlsafe(32)
    target = request.args.get("next", "")
    if not target.startswith("/") or target.startswith("//") or "\\" in target:
        target = url_for("dashboard")
    return redirect(target, code=303)


@app.route("/logout", methods=["POST"])
def admin_logout():
    session.clear()
    return redirect(url_for("admin_login"), code=303)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
REPORT_FOLDER = os.path.join(BASE_DIR, "reports")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv", "webm"
}

# Keep these in sync with trustvault_media/common.py. The detector currently
# supports these image and video formats only.
MEDIA_ANALYSIS_EXTENSIONS = {"jpg", "jpeg", "png", "mp4", "avi", "mov"}


# =====================================
# FILE VALIDATION
# =====================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =====================================
# DATABASE RECORDS
# =====================================

def get_evidence_records():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, filename, sha256_hash, registered_at
            FROM evidence
            ORDER BY id DESC
        """)

        return cursor.fetchall()

    finally:
        connection.close()


# =====================================
# RESULT PAGE
# =====================================

RESULT_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>TRUSTVAULT Result</title>

    <style>
        body {
            background: #101827;
            color: white;
            font-family: Arial, sans-serif;
            padding: 24px;
            line-height: 1.5;
        }

        .card {
            background: #1c2b42;
            padding: 30px;
            border-radius: 12px;
            max-width: 900px;
            margin: 0 auto;
        }

        h1 { color: #42c8e8; }

        .success { color: #55d68b; }
        .error { color: #ff7070; }

        .error-note {
            border-left: 4px solid #ff7070;
            background: #26344a;
            border-radius: 6px;
            padding: 14px 16px;
            margin: 22px 0;
        }

        .actions { margin-top: 28px; }

        @media (max-width: 600px) {
            body { padding: 12px; }
            .card { padding: 22px; margin: 0 auto; }
        }

        a { color: #42c8e8; }

        code { overflow-wrap: anywhere; }

        .report-link {
            display: inline-block;
            margin: 20px 0;
            padding: 12px 18px;
            background: #1685c5;
            color: white;
            text-decoration: none;
            border-radius: 6px;
            font-weight: bold;
        }

        .report-link:hover {
            background: #106a9e;
        }
    </style>
</head>

<body>

<div class="card">

    <h1>TRUSTVAULT</h1>

    <h2 class="{{ 'success' if success else 'error' }}">
        {{ heading }}
    </h2>

    <p>{{ message }}</p>

    {% if heading == 'UPLOAD ERROR' %}
        <div class="error-note" role="alert">
            <strong>Your upload is still on this server.</strong>
            <p>Check the Evidence list on the dashboard before uploading again. If the item is missing, contact your administrator and include the time of this upload.</p>
        </div>
    {% endif %}

    {% if evidence_id %}
        <p>Evidence ID: {{ evidence_id }}</p>
    {% endif %}

    {% if filename %}
        <p>Filename: {{ filename }}</p>
    {% endif %}

    {% if file_hash %}
        <p>SHA-256: <code>{{ file_hash }}</code></p>
    {% endif %}

    {% if signature_status %}
        <p>Digital Signature: {{ signature_status }}</p>
    {% endif %}

    {% if integrity_status %}
        <p>Video Integrity: {{ integrity_status }}</p>
    {% endif %}

    {% if report_filename %}
        <a class="report-link"
           href="{{ url_for('download_report', filename=report_filename) }}">
            DOWNLOAD VERIFICATION REPORT
        </a>
    {% endif %}

    <div class="actions"><a href="/">Back to Dashboard</a></div>

</div>

</body>
</html>
"""


def show_result(
    heading,
    message,
    success=False,
    evidence_id=None,
    filename=None,
    file_hash=None,
    signature_status=None,
    integrity_status=None,
    report_filename=None
):

    return render_template_string(
        RESULT_TEMPLATE,
        heading=heading,
        message=message,
        success=success,
        evidence_id=evidence_id,
        filename=filename,
        file_hash=file_hash,
        signature_status=signature_status,
        integrity_status=integrity_status,
        report_filename=report_filename
    )


# =====================================
# AUDIT SECURITY STATUS
# =====================================

def get_audit_security_status():

    audit_chain_status = "ERROR"
    checkpoint_status = "ERROR"

    try:

        audit_chain_valid = verify_audit_chain()

        audit_chain_status = (
            "VERIFIED"
            if audit_chain_valid
            else "FAILED"
        )

    except Exception:

        app.logger.exception(
            "Audit chain verification error"
        )

    try:

        checkpoint_valid = verify_audit_checkpoint()

        checkpoint_status = (
            "VERIFIED"
            if checkpoint_valid
            else "FAILED"
        )

    except Exception:

        app.logger.exception(
            "Audit checkpoint verification error"
        )

    return audit_chain_status, checkpoint_status


# =====================================
# DASHBOARD
# =====================================

@app.route("/")
def dashboard():

    records = get_evidence_records()

    return render_template(
        "index.html",
        records=records
    )


# =====================================
# AI / FACE MANIPULATION SCREENING
# =====================================

@lru_cache(maxsize=1)
def get_media_analyzer():
    # The package lives directly under the repository root.
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    from trustvault_media.pipeline import MediaAnalyzer
    return MediaAnalyzer()


@app.route("/analyze-media", methods=["GET", "POST"])
def analyze_media():
    if request.method == "GET":
        return render_template("media_analysis.html")

    media = request.files.get("media")
    if not media or not media.filename:
        return render_template(
            "media_analysis.html",
            error="Choose an image or video to analyze."
        ), 400

    filename = secure_filename(media.filename)
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in MEDIA_ANALYSIS_EXTENSIONS:
        return render_template(
            "media_analysis.html",
            error="Supported formats: JPG, JPEG, PNG, MP4, AVI, and MOV."
        ), 400

    temp_name = "analysis_" + uuid.uuid4().hex + "_" + filename
    file_path = os.path.join(UPLOAD_FOLDER, temp_name)
    media.save(file_path)

    try:
        report = get_media_analyzer().analyse(file_path)
        report["submitted_filename"] = filename
        report["sha256"] = calculate_sha256(file_path)
        return render_template("media_analysis.html", report=report)
    except Exception:
        app.logger.exception("Media screening failed")
        return render_template(
            "media_analysis.html",
            error=("Screening could not run. A required model or dependency may "
                   "be unavailable; check the Flask terminal for details.")
        ), 503
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


# =====================================
# VIDEO REGISTRATION
# =====================================

@app.route("/upload", methods=["POST"])
def upload_video():

    if "video" not in request.files:

        return show_result(
            "UPLOAD FAILED",
            "No video selected."
        )

    video = request.files["video"]

    if not video.filename:

        return show_result(
            "UPLOAD FAILED",
            "Please select a video."
        )

    if not allowed_file(video.filename):

        return show_result(
            "INVALID FILE",
            "Supported formats: MP4, AVI, MOV, MKV, WEBM."
        )

    original_filename = secure_filename(video.filename)

    unique_filename = (
        uuid.uuid4().hex + "_" + original_filename
    )

    file_path = os.path.join(
        UPLOAD_FOLDER,
        unique_filename
    )

    try:
        video.save(file_path)
        evidence_id = register_evidence(file_path)
        if evidence_id is None:
            return show_result(
                "REGISTRATION FAILED",
                "Evidence could not be registered. The uploaded file was retained for safe review.",
            ), 503
        file_hash = calculate_sha256(file_path)
    except Exception:
        # Registration may have committed before an I/O or connection error was
        # reported. Keep the uploaded original to avoid a DB-to-file mismatch.
        app.logger.exception("Evidence registration failed; uploaded bytes retained")
        return show_result(
            "UPLOAD ERROR",
            "Registration could not be confirmed. The uploaded file was retained; check the evidence list before retrying.",
        ), 503

    try:
        log_activity("EVIDENCE REGISTERED", evidence_id, original_filename)
    except Exception:
        app.logger.exception("Evidence registered but its audit event could not be recorded")
        return show_result(
            "EVIDENCE REGISTERED — AUDIT ISSUE",
            "Evidence was registered and retained, but its audit event could not be recorded. Contact the administrator.",
            success=False, evidence_id=evidence_id, filename=original_filename,
            file_hash=file_hash,
        ), 503

    return show_result(
        "EVIDENCE REGISTERED SUCCESSFULLY",
        "Video registered and SHA-256 fingerprint stored.",
        success=True,
        evidence_id=evidence_id,
        filename=original_filename,
        file_hash=file_hash,
    )


# =====================================
# VERIFY EVIDENCE FROM DASHBOARD
# =====================================

@app.route("/verify", methods=["POST"])
def start_verification():

    evidence_id = request.form.get(
        "evidence_id", ""
    ).strip()

    if not evidence_id.isdigit():

        return show_result(
            "INVALID EVIDENCE ID",
            "Enter a valid Evidence ID."
        )

    return verify_video(int(evidence_id))


# =====================================
# EVIDENCE VERIFICATION
# =====================================

@app.route("/verify/<int:evidence_id>", methods=["GET", "POST"])
def verify_video(evidence_id):

    if request.method == "GET":

        return render_template_string("""
        <html>

        <head>
            <title>TRUSTVAULT Verification</title>
        </head>

        <body style="background:#101827;color:white;
                     font-family:Arial;padding:40px;">

            <h1 style="color:#42c8e8">
                TRUSTVAULT Verification
            </h1>

            <h3>Evidence ID: {{ evidence_id }}</h3>

            <form method="POST" enctype="multipart/form-data">

                <input type="hidden" name="csrf_token" value="{{ csrf_token }}">

                <input type="file" name="video"
                       accept="video/*" required>

                <br><br>

                <button type="submit">
                    Verify Evidence
                </button>

            </form>

            <br>

            <a href="/" style="color:#42c8e8">
                Back to Dashboard
            </a>

        </body>
        </html>
        """, evidence_id=evidence_id)

    if "video" not in request.files:

        return show_result(
            "VERIFICATION FAILED",
            "No video submitted."
        )

    video = request.files["video"]

    if not video.filename or not allowed_file(video.filename):

        return show_result(
            "INVALID FILE",
            "Please select a supported video."
        )

    filename = secure_filename(video.filename)

    temporary_name = (
        "verify_" + uuid.uuid4().hex + "_" + filename
    )

    file_path = os.path.join(
        UPLOAD_FOLDER,
        temporary_name
    )

    try:

        video.save(file_path)

        # STEP 1: GET DETAILED VERIFICATION RESULT

        report_data = verify_evidence_detailed(
            evidence_id,
            file_path
        )

        report_data["submitted_filename"] = filename

        result = (
            report_data["verification_status"]
            == "INTEGRITY VERIFIED"
        )

        # STEP 2: RECORD VERIFICATION EVENT

        log_activity(
            "INTEGRITY VERIFIED" if result
            else "INTEGRITY MISMATCH",
            evidence_id,
            filename
        )

        # STEP 3: VERIFY AUDIT CHAIN AND CHECKPOINT

        audit_chain_status, checkpoint_status = (
            get_audit_security_status()
        )

        # STEP 4: ADD AUDIT RESULTS TO PDF DATA

        report_data["audit_chain_status"] = (
            audit_chain_status
        )

        report_data["checkpoint_status"] = (
            checkpoint_status
        )

        # STEP 5: GENERATE PDF REPORT

        report_path = generate_verification_report(
            report_data
        )

        report_filename = os.path.basename(report_path)

        # STEP 6: DISPLAY SUCCESS RESULT

        if result:

            return show_result(
                "INTEGRITY VERIFIED",
                "Submitted video matches registered evidence.",
                success=True,
                evidence_id=evidence_id,
                filename=filename,
                signature_status=report_data["signature_status"],
                integrity_status=report_data["integrity_status"],
                report_filename=report_filename
            )

        # STEP 7: DISPLAY FAILURE RESULT

        return show_result(
            report_data["verification_status"],
            "Verification was unsuccessful. Check the PDF report for details.",
            evidence_id=evidence_id,
            filename=filename,
            signature_status=report_data["signature_status"],
            integrity_status=report_data["integrity_status"],
            report_filename=report_filename
        )

    except Exception:

        app.logger.exception("Verification error")

        return show_result(
            "VERIFICATION ERROR",
            "Check the Flask terminal for details."
        )

    finally:

        if os.path.exists(file_path):
            os.remove(file_path)


# =====================================
# DOWNLOAD VERIFICATION REPORT
# =====================================

@app.route("/reports/<path:filename>")
def download_report(filename):

    return send_from_directory(
        app.config.get("REPORT_FOLDER", REPORT_FOLDER),
        filename,
        as_attachment=True
    )


# =====================================
# EVIDENCE HISTORY
# =====================================

@app.route("/evidence")
def evidence_list():

    records = get_evidence_records()

    return render_template_string("""
    <html>

    <head>
        <title>TRUSTVAULT Evidence</title>
    </head>

    <body style="background:#101827;color:white;
                 font-family:Arial;padding:30px;">

        <h1 style="color:#42c8e8">
            TRUSTVAULT Evidence Records
        </h1>

        <table border="1" cellpadding="10"
               cellspacing="0">

            <tr>
                <th>ID</th>
                <th>Filename</th>
                <th>SHA-256</th>
                <th>Registered At</th>
                <th>Action</th>
            </tr>

            {% for record in records %}

            <tr>
                <td>{{ record[0] }}</td>
                <td>{{ record[1] }}</td>
                <td>{{ record[2] }}</td>
                <td>{{ record[3] }}</td>

                <td>
                    <a style="color:#42c8e8"
                       href="{{ url_for(
                           'verify_video',
                           evidence_id=record[0]
                       ) }}">
                       Verify
                    </a>
                </td>
            </tr>

            {% endfor %}

        </table>

        <br>

        <a href="/" style="color:#42c8e8">
            Back to Dashboard
        </a>

    </body>
    </html>
    """, records=records)


# =====================================
# AUDIT TRAIL + INTEGRITY VERIFICATION
# =====================================

@app.route("/audit", methods=["GET", "POST"])
def audit_trail():

    integrity_result = None
    checkpoint_result = None

    if request.method == "POST":

        integrity_result = verify_audit_chain()

        checkpoint_result = verify_audit_checkpoint()

    try:
        logs = get_audit_logs()
    except (OSError, ValueError):
        app.logger.exception("Could not load audit logs")
        logs = []

    return render_template_string("""
    <!DOCTYPE html>
    <html>

    <head>
        <title>TRUSTVAULT Audit Trail</title>

        <style>

            body {
                background: #101827;
                color: white;
                font-family: Arial;
                padding: 30px;
            }

            h1 {
                color: #42c8e8;
            }

            .verify-card {
                background: #1c2b42;
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 25px;
            }

            button {
                background: #1685c5;
                color: white;
                border: none;
                padding: 12px 20px;
                border-radius: 6px;
                cursor: pointer;
                font-weight: bold;
            }

            button:hover {
                background: #106a9e;
            }

            .success {
                color: #55d68b;
                font-weight: bold;
            }

            .error {
                color: #ff7070;
                font-weight: bold;
            }

            table {
                width: 100%;
                border-collapse: collapse;
                background: #1c2b42;
            }

            th, td {
                padding: 14px;
                border: 1px solid #344a65;
                text-align: left;
            }

            th {
                color: #42c8e8;
                background: #202f46;
            }

            tr:hover {
                background: #293c56;
            }

            .badge {
                display: inline-block;
                padding: 6px 12px;
                border-radius: 6px;
                font-size: 12px;
                font-weight: bold;
            }

            .registration {
                background: #164e35;
                color: #55d68b;
            }

            .verification {
                background: #173c63;
                color: #60baff;
            }

            .mismatch {
                background: #642b32;
                color: #ff7777;
            }

            .unknown {
                background: #374151;
                color: #d1d5db;
            }

            a {
                color: #42c8e8;
            }

        </style>

    </head>

    <body>

        <h1>TRUSTVAULT Audit Trail</h1>

        <div class="verify-card">

            <h2>Audit Integrity Verification</h2>

            <p>
                Verify whether the stored audit records
                and their SHA-256 hash chain are valid.
            </p>

            <form method="POST">

                <input type="hidden" name="csrf_token" value="{{ csrf_token }}">

                <button type="submit">
                    VERIFY AUDIT INTEGRITY
                </button>

            </form>

            {% if integrity_result is not none %}

                {% if integrity_result %}

                    <h3 class="success">
                        AUDIT CHAIN VERIFIED
                    </h3>

                    <p>
                        All {{ logs|length }} available
                        records passed verification.
                    </p>

                {% else %}

                    <h3 class="error">
                        AUDIT INTEGRITY CHECK FAILED
                    </h3>

                    <p>
                        The audit chain could not be verified.
                        Check the Flask terminal for details.
                    </p>

                {% endif %}

            {% endif %}

            {% if checkpoint_result is not none %}

                {% if checkpoint_result %}

                    <h3 class="success">
                        DIGITAL CHECKPOINT VERIFIED
                    </h3>

                    <p>
                        The digitally signed audit checkpoint is valid.
                    </p>

                {% else %}

                    <h3 class="error">
                        DIGITAL CHECKPOINT VERIFICATION FAILED
                    </h3>

                    <p>
                        The checkpoint could not be verified.
                        Check the Flask terminal for details.
                    </p>

                {% endif %}

            {% endif %}

        </div>


        <h2>Audit Records</h2>

        <table>

            <tr>
                <th>Timestamp</th>
                <th>Action</th>
                <th>Evidence ID</th>
                <th>Details</th>
            </tr>

            {% for log in logs %}

                {% set event_name = log.get('event') or log.get('action') or 'UNKNOWN' %}

                {% set normalized = event_name.upper().replace(' ', '_') %}

                {% if normalized in ['REGISTRATION', 'EVIDENCE_REGISTERED'] %}

                    {% set badge_class = 'registration' %}
                    {% set display_name = 'REGISTERED' %}

                {% elif normalized in ['VERIFICATION', 'INTEGRITY_VERIFIED'] %}

                    {% set badge_class = 'verification' %}
                    {% set display_name = 'VERIFIED' %}

                {% elif normalized in ['INTEGRITY_MISMATCH', 'MISMATCH'] %}

                    {% set badge_class = 'mismatch' %}
                    {% set display_name = 'MISMATCH' %}

                {% else %}

                    {% set badge_class = 'unknown' %}
                    {% set display_name = event_name %}

                {% endif %}

            <tr>

                <td>{{ log.get('timestamp', '-') }}</td>

                <td>
                    <span class="badge {{ badge_class }}">
                        {{ display_name }}
                    </span>
                </td>

                <td>{{ log.get('evidence_id') or '-' }}</td>

                <td>{{ log.get('details', '-') }}</td>

            </tr>

            {% else %}

            <tr>
                <td colspan="4">
                    No audit records found.
                </td>
            </tr>

            {% endfor %}

        </table>

        <br>

        <a href="/">Back to Dashboard</a>

    </body>
    </html>
    """,
        logs=logs,
        integrity_result=integrity_result,
        checkpoint_result=checkpoint_result
    )


# Register analysis routes only after the application and its route helpers exist.
app.register_blueprint(analysis_blueprint)


# =====================================
# ERROR HANDLING
# =====================================

@app.errorhandler(413)
def file_too_large(error):

    return show_result(
        "FILE TOO LARGE",
        "Maximum upload size is 500 MB."
    ), 413


# =====================================
# START APPLICATION
# =====================================

if __name__ == "__main__":

    if not _auth_configuration_ready():
        raise SystemExit(
            "TRUSTVAULT will not start without TRUSTVAULT_SECRET_KEY, "
            "TRUSTVAULT_ADMIN_USERNAME and TRUSTVAULT_ADMIN_PASSWORD_HASH."
        )

    initialize_database()
    analysis_jobs.initialize_analysis_jobs()

    print("================================")
    print("       TRUSTVAULT SERVER")
    print("================================")

    print("Dashboard: http://127.0.0.1:5000")
    print("Evidence:  http://127.0.0.1:5000/evidence")
    print("Audit:     http://127.0.0.1:5000/audit")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
