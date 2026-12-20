# Phase 5 Final Validation

## Actual architecture

- Flask application: `app.py`
- Persistent evidence: `database/database.py` and `trustvault.db`
- Isolated analysis jobs: `database/analysis_jobs.py`
- Audit hash chain: `security/chain_of_custody.py`
- Audit checkpoints: `security/audit_checkpoint.py`
- Ed25519 signing and verification: `security/digital_signature.py`
- Evidence SHA-256 registration and verification: `integrity/verification.py`
- Job preparation: `video_analysis/service.py`
- Worker execution: `video_analysis/worker.py`
- Worker singleton launcher: `video_analysis/worker_launcher.py`
- Flask job integration: `video_analysis/flask_routes.py`

## Authentication configuration

Phase 5 uses fail-closed administrator authentication. The following environment variables are required:

- `TRUSTVAULT_SECRET_KEY`: at least 32 UTF-8 bytes
- `TRUSTVAULT_ADMIN_USERNAME`
- `TRUSTVAULT_ADMIN_PASSWORD_HASH`: Werkzeug `scrypt:` or `pbkdf2:` hash

Optional settings:

- `TRUSTVAULT_COOKIE_SECURE`, default `true`
- `TRUSTVAULT_ANALYSIS_DB`
- `TRUSTVAULT_EVIDENCE_ROOT`
- `TRUSTVAULT_ANALYSIS_OUTPUT_ROOT`

Sessions are HTTP-only and SameSite=Lax. Authentication now has an explicit
authenticated timestamp and expires after `PERMANENT_SESSION_LIFETIME`
(30 minutes by default). Requests renew the timestamp when
`SESSION_REFRESH_EACH_REQUEST` is enabled. Logout clears the session.

## Analysis job lifecycle

`QUEUED -> RUNNING -> COMPLEPLETED|FAILED|CANCELLED`

Only queued jobs can start. Running jobs are terminal when completed or failed.
Each transition appends an immutable manifest snapshot. Job creation verifies
the registered evidence ID, registered SHA-256, filename, output containment,
duplicate ID, and configuration. Evidence and output roots must be separate.

Supported operations:

- `metadata`: supported worker callable
- `frame_summary`: supported worker callable
- `regional_sequence`: unavailable; no interactive or safe callable implementation

The worker uses a cross-process singleton lock, a bounded child process,
wall-clock timeout, input/output size limits, expected artifact allowlists,
and evidence re-verification after execution.

## Audit and checkpoint behavior

Audit appends are serialized with a process lock and append atomically. Invalid
chains reject new events without rewriting history. Audit checkpoints retain
their signed prefix and remain valid after compatible later appends.

Ed25519 signatures are verified against the canonical JSON record. Production
private/public key files were not generated or modified during this validation.

## Artifact protection

Job artifacts and downloads are restricted to approved filenames, contained
inside the configured output root, and reject traversal, symlinks, junctions,
nested directories, duplicate references, and unexpected files.

## Application startup

Install dependencies and run the application with:

```powershell
python -m pip install -r requirements.txt
python app.py
```

The app fails closed with HTTP 503 until the required authentication
environment variables are configured.

## Testing

Executed:

```powershell
python -m pytest -q tests
```

Result: 135 passed, 1 skipped. The skipped test requires a real Windows
symlink, which is not permitted in this environment. The test suite uses
temporary databases, temporary evidence, temporary output directories, and
isolated Ed25519 keypairs. It does not run the prohibited root
`test_signature.py`.

Coverage includes authentication, password hashes, session expiry, CSRF,
route authorization, evidence registration and verification, audit concurrency,
audit checkpoint compatibility, analysis jobs, worker recovery, worker limits,
Flask integration, artifact traversal, and failure handling.

## Security assumptions

- TLS terminates outside or in front of Flask in a network deployment.
- The administrator secret and password hash are supplied by the deployment
  environment and are not stored in source.
- A deployment with multiple web processes needs a trusted shared session
  secret and an appropriate external request rate limiter.
- `regional_sequence` remains disabled until a safe, tested callable replaces
  its interactive legacy implementation.
