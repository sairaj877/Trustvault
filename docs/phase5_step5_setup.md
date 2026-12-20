# Phase 5 Step 5: Flask setup

The Flask application fails closed unless all three administrator settings are
present:

- `TRUSTVAULT_SECRET_KEY`: a random secret with at least 32 UTF-8 bytes.
- `TRUSTVAULT_ADMIN_USERNAME`: the one administrator login name.
- `TRUSTVAULT_ADMIN_PASSWORD_HASH`: a Werkzeug `scrypt` or `pbkdf2` password hash.

Do not put these values in source control. Store them in the deployment's
secret manager or process environment. Generate the password hash locally with
the same Python environment used to run TRUSTVAULT:

```powershell
python -c "from getpass import getpass; from werkzeug.security import generate_password_hash; print(generate_password_hash(getpass('Admin password: '), method='scrypt'))"
```

Generate the Flask secret separately and store it as a secret:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

For a local HTTPS deployment, set `TRUSTVAULT_COOKIE_SECURE=true` (the
default). For a local loopback-only HTTP development session, it can be set to
`false`; never use that setting on a network-facing deployment. Cookies are
HTTP-only, SameSite Lax, and expire after 30 minutes of inactivity.

Set optional analysis paths only for a deliberately isolated deployment:

- `TRUSTVAULT_ANALYSIS_DB`
- `TRUSTVAULT_EVIDENCE_ROOT`
- `TRUSTVAULT_ANALYSIS_OUTPUT_ROOT`

Start Flask with `python app.py`. A job is launched only after an authenticated
administrator submits it or explicitly starts a queued job. The launcher starts
one detached worker process, which takes a cross-process lock and handles one
job. The job page shows the worker process ID after launch. To stop that
worker, stop its process from the same Windows session; the database will leave
an interrupted job in `RUNNING`. After confirming the worker is stopped, use
the existing explicit recovery API from an operator console; there is no
automatic retry. If worker startup fails before claiming the job, the job
remains `QUEUED` and can be started again from its page.

If the Flask process is forcibly terminated during the small launch handshake,
inspect the `.worker.launch` marker under the configured analysis output root.
Remove it only after confirming no worker process is starting or running. The
worker itself holds `.worker.lock` until it exits.

The current app is intended for one local administrator. Deployments with
multiple web-server processes should put the app behind TLS and an appropriate
request rate limiter. Audit-chain write serialization remains a separate
follow-up item.
