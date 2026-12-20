"""Controlled one-job subprocess launcher for the Flask analysis blueprint."""

import argparse
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
from pathlib import Path

from filelock import FileLock, Timeout

from database import analysis_jobs


JOB_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,128}\Z")
_launch_guard = threading.Lock()
STARTUP_TIMEOUT_SECONDS = 8


def launch_job(job_id, *, db_path=analysis_jobs.DEFAULT_DB_PATH,
               evidence_root=analysis_jobs.DEFAULT_EVIDENCE_ROOT,
               output_root=analysis_jobs.DEFAULT_OUTPUT_ROOT):
    """Start one detached worker process and wait for its lock-held ready signal."""
    if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
        return {"ok": False, "code": "INVALID_JOB_ID", "message": "A valid job ID is required."}

    try:
        output_root = Path(output_root).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError):
        return {"ok": False, "code": "WORKER_LAUNCH_FAILED", "message": "The configured worker output location is unavailable."}
    lock_path = output_root / ".worker.lock"
    reservation_path = output_root / ".worker.launch"
    if _is_link_or_junction(lock_path) or _is_link_or_junction(reservation_path):
        return {"ok": False, "code": "WORKER_LAUNCH_FAILED", "message": "Worker lock paths cannot be symbolic links or junctions."}
    with _launch_guard:
        # Fast rejection when the singleton worker is already running.
        try:
            probe = FileLock(str(lock_path), timeout=0)
            probe.acquire(timeout=0)
            probe.release()
        except Timeout:
            return {"ok": False, "code": "WORKER_BUSY", "message": "Another analysis job is already running."}
        except OSError:
            return {"ok": False, "code": "WORKER_LAUNCH_FAILED", "message": "The worker lock could not be opened."}

        reservation = secrets.token_hex(24)
        try:
            with reservation_path.open("x", encoding="ascii") as stream:
                stream.write(reservation)
        except FileExistsError:
            return {"ok": False, "code": "WORKER_BUSY", "message": "A worker launch is already in progress."}
        except OSError:
            return {"ok": False, "code": "WORKER_LAUNCH_FAILED", "message": "The worker launch reservation could not be created."}

        environment = os.environ.copy()
        environment.update({
            "TRUSTVAULT_ANALYSIS_DB": str(Path(db_path).resolve()),
            "TRUSTVAULT_EVIDENCE_ROOT": str(Path(evidence_root).resolve()),
            "TRUSTVAULT_ANALYSIS_OUTPUT_ROOT": str(output_root),
            "TRUSTVAULT_WORKER_RESERVATION": str(reservation_path),
            "TRUSTVAULT_WORKER_RESERVATION_TOKEN": reservation,
        })
        command = [sys.executable, "-m", "video_analysis.worker_launcher", "--job-id", job_id]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            process = subprocess.Popen(
                command, cwd=str(Path(__file__).resolve().parent.parent), env=environment,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace", close_fds=True,
                creationflags=creation_flags,
            )
        except OSError:
            _remove_reservation(reservation_path, reservation)
            return {"ok": False, "code": "WORKER_LAUNCH_FAILED", "message": "The analysis worker could not be started."}

        ready_line = queue.Queue(maxsize=1)

        def read_ready():
            try:
                ready_line.put(process.stdout.readline() if process.stdout else "")
            except (OSError, ValueError):
                ready_line.put("")

        reader = threading.Thread(target=read_ready, name="trustvault-worker-ready", daemon=True)
        reader.start()
        try:
            line = ready_line.get(timeout=STARTUP_TIMEOUT_SECONDS).strip()
        except queue.Empty:
            line = ""
        finally:
            if process.stdout:
                process.stdout.close()
        match = re.fullmatch(r"READY ([0-9]+)", line)
        if not match:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            _remove_reservation(reservation_path, reservation)
            return {"ok": False, "code": "WORKER_LAUNCH_FAILED",
                    "message": "The worker did not confirm that it acquired the execution lock."}
        return {"ok": True, "pid": int(match.group(1))}


def _remove_reservation(path, token):
    try:
        if Path(path).read_text(encoding="ascii") == token:
            Path(path).unlink()
    except (OSError, UnicodeError):
        pass


def _is_link_or_junction(path):
    path = Path(path)
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction and is_junction())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one queued TRUSTVAULT analysis job.")
    parser.add_argument("--job-id", required=True)
    arguments = parser.parse_args(argv)
    if not JOB_ID_PATTERN.fullmatch(arguments.job_id):
        return 2

    output_root = Path(os.environ.get("TRUSTVAULT_ANALYSIS_OUTPUT_ROOT", analysis_jobs.DEFAULT_OUTPUT_ROOT)).resolve()
    lock_path = output_root / ".worker.lock"
    try:
        with FileLock(str(lock_path), timeout=0):
            reservation_path = os.environ.get("TRUSTVAULT_WORKER_RESERVATION")
            reservation_token = os.environ.get("TRUSTVAULT_WORKER_RESERVATION_TOKEN")
            if reservation_path and reservation_token:
                _remove_reservation(reservation_path, reservation_token)
            print("READY {}".format(os.getpid()), flush=True)
            from video_analysis.worker import AnalysisWorker

            worker = AnalysisWorker(
                db_path=os.environ.get("TRUSTVAULT_ANALYSIS_DB", str(analysis_jobs.DEFAULT_DB_PATH)),
                evidence_root=os.environ.get("TRUSTVAULT_EVIDENCE_ROOT", str(analysis_jobs.DEFAULT_EVIDENCE_ROOT)),
                output_root=output_root,
            )
            result = worker.run_job(arguments.job_id)
            return 0 if result.get("ok") else 1
    except Timeout:
        return 3
    except Exception:
        # Keep internal paths, exception text and configuration out of CLI/web output.
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
