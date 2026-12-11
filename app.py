
import os
import uuid
from security.audit_checkpoint import verify_audit_checkpoint

from flask import (
    Flask,
    render_template,
    request,
    render_template_string
)

from werkzeug.utils import secure_filename

from integrity.verification import (
    register_evidence,
    verify_evidence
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


# =====================================
# FLASK CONFIGURATION
# =====================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv", "webm"
}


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
            font-family: Arial;
            padding: 40px;
        }

        .card {
            background: #1c2b42;
            padding: 30px;
            border-radius: 12px;
            max-width: 750px;
            margin: 50px auto;
        }

        h1 { color: #42c8e8; }

        .success { color: #55d68b; }
        .error { color: #ff7070; }

        a { color: #42c8e8; }

        code { overflow-wrap: anywhere; }
    </style>
</head>

<body>

<div class="card">

    <h1>TRUSTVAULT</h1>

    <h2 class="{{ 'success' if success else 'error' }}">
        {{ heading }}
    </h2>

    <p>{{ message }}</p>

    {% if evidence_id %}
        <p>Evidence ID: {{ evidence_id }}</p>
    {% endif %}

    {% if filename %}
        <p>Filename: {{ filename }}</p>
    {% endif %}

    {% if file_hash %}
        <p>SHA-256: <code>{{ file_hash }}</code></p>
    {% endif %}

    <a href="/">Back to Dashboard</a>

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
    file_hash=None
):

    return render_template_string(
        RESULT_TEMPLATE,
        heading=heading,
        message=message,
        success=success,
        evidence_id=evidence_id,
        filename=filename,
        file_hash=file_hash
    )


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

            os.remove(file_path)

            return show_result(
                "REGISTRATION FAILED",
                "Evidence could not be registered."
            )

        file_hash = calculate_sha256(file_path)

        # AUDIT LOG: REGISTRATION

        log_activity(
            "EVIDENCE REGISTERED",
            evidence_id,
            original_filename
        )

        return show_result(
            "EVIDENCE REGISTERED SUCCESSFULLY",
            "Video registered and SHA-256 fingerprint stored.",
            success=True,
            evidence_id=evidence_id,
            filename=original_filename,
            file_hash=file_hash
        )

    except Exception:

        app.logger.exception("Upload error")

        if os.path.exists(file_path):
            os.remove(file_path)

        return show_result(
            "UPLOAD ERROR",
            "Check the Flask terminal for details."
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

        result = verify_evidence(
            evidence_id,
            file_path
        )

        # AUDIT LOG: VERIFICATION

        log_activity(
            "INTEGRITY VERIFIED" if result
            else "INTEGRITY MISMATCH",
            evidence_id,
            filename
        )

        if result:

            return show_result(
                "INTEGRITY VERIFIED",
                "Submitted video matches registered evidence.",
                success=True,
                evidence_id=evidence_id,
                filename=filename
            )

        return show_result(
            "INTEGRITY MISMATCH",
            "Submitted video differs from registered evidence.",
            evidence_id=evidence_id,
            filename=filename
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

    # Verify both systems when button is clicked
    if request.method == "POST":

        # Verify SHA-256 hash chain
        integrity_result = verify_audit_chain()

        # Verify digitally signed checkpoint
        checkpoint_result = verify_audit_checkpoint()

    try:
        logs = get_audit_logs()
    except (OSError, ValueError):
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

                <button type="submit">
                    VERIFY AUDIT INTEGRITY
                </button>

            </form>

            <!-- SHA-256 HASH CHAIN RESULT -->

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


            <!-- DIGITAL CHECKPOINT RESULT -->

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

    initialize_database()

    print("================================")
    print("       TRUSTVAULT SERVER")
    print("================================")

    print("Dashboard: http://127.0.0.1:5000")
    print("Evidence:  http://127.0.0.1:5000/evidence")
    print("Audit:     http://127.0.0.1:5000/audit")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
