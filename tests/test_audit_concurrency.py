import json
import multiprocessing
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from security import audit_checkpoint, chain_of_custody, digital_signature


def _append_in_process(log_file, database_dir, event_name, barrier):
    from security import chain_of_custody as child_chain
    child_chain.LOG_FILE = str(log_file)
    child_chain.DATABASE_DIR = str(database_dir)
    barrier.wait(timeout=10)
    child_chain.add_audit_event(event_name, evidence_id=17, details="isolated process append")


def _pause_before_atomic_replace(log_file, database_dir, marker_file):
    from security import chain_of_custody as child_chain
    child_chain.LOG_FILE = str(log_file)
    child_chain.DATABASE_DIR = str(database_dir)

    def pause_replace(temporary_path, destination_path):
        Path(marker_file).write_text(str(temporary_path), encoding="utf-8")
        while True:
            time.sleep(1)

    child_chain.os.replace = pause_replace
    child_chain.add_audit_event("INTERRUPTED_CANDIDATE", 19, "isolated interruption fixture")


@pytest.fixture
def isolated_audit(monkeypatch, tmp_path):
    database_dir = tmp_path / "database"
    database_dir.mkdir()
    log_file = database_dir / "audit_log.json"
    log_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(chain_of_custody, "DATABASE_DIR", str(database_dir))
    monkeypatch.setattr(chain_of_custody, "LOG_FILE", str(log_file))
    return database_dir, log_file


def test_sequential_appends_preserve_existing_history_and_hash_chain(isolated_audit):
    _, log_file = isolated_audit
    first_id = chain_of_custody.add_audit_event("FIRST", 17, "fixture one")
    first_record = chain_of_custody.load_audit_logs()[0].copy()
    second_id = chain_of_custody.add_audit_event("SECOND", 18, "fixture two")
    records = chain_of_custody.load_audit_logs()
    assert (first_id, second_id) == (1, 2)
    assert records[0] == first_record
    assert [row["event"] for row in records] == ["FIRST", "SECOND"]
    assert chain_of_custody._verify_records(records)
    assert json.loads(log_file.read_text(encoding="utf-8")) == records


def test_multiple_process_appends_are_serialized_and_ordered(isolated_audit):
    database_dir, log_file = isolated_audit
    count = 8
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(count)
    processes = [
        context.Process(target=_append_in_process,
                        args=(str(log_file), str(database_dir), "PROCESS_{}".format(index), barrier))
        for index in range(count)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=20)
    try:
        assert all(not process.is_alive() for process in processes)
        assert [process.exitcode for process in processes] == [0] * count
        records = chain_of_custody.load_audit_logs()
        assert len(records) == count
        assert [record["event_id"] for record in records] == list(range(1, count + 1))
        assert {record["event"] for record in records} == {"PROCESS_{}".format(i) for i in range(count)}
        assert chain_of_custody._verify_records(records)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


def test_failed_atomic_replace_preserves_previous_log_and_surfaces_error(isolated_audit, monkeypatch):
    database_dir, log_file = isolated_audit
    chain_of_custody.add_audit_event("PRESERVED", 17, "history before failure")
    previous_bytes = log_file.read_bytes()

    def fail_replace(source, destination):
        raise OSError("isolated replace failure")

    monkeypatch.setattr(chain_of_custody.os, "replace", fail_replace)
    with pytest.raises(OSError, match="isolated replace failure"):
        chain_of_custody.add_audit_event("NOT_COMMITTED", 18, "must be retried by caller")
    assert log_file.read_bytes() == previous_bytes
    assert [record["event"] for record in chain_of_custody.load_audit_logs()] == ["PRESERVED"]
    assert list(database_dir.glob(".audit_log_*.tmp")) == []


def test_process_interruption_before_replace_keeps_previous_log_readable(isolated_audit, tmp_path):
    database_dir, log_file = isolated_audit
    chain_of_custody.add_audit_event("COMMITTED_BEFORE", 17, "baseline")
    previous_bytes = log_file.read_bytes()
    marker = tmp_path / "writer-ready.txt"
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_pause_before_atomic_replace,
                              args=(str(log_file), str(database_dir), str(marker)))
    process.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.05)
        assert marker.exists(), "writer did not reach the pre-replace pause"
        process.terminate()
        process.join(timeout=5)
        assert not process.is_alive()
        assert log_file.read_bytes() == previous_bytes
        records = chain_of_custody.load_audit_logs()
        assert [record["event"] for record in records] == ["COMMITTED_BEFORE"]
        assert chain_of_custody._verify_records(records)
        abandoned = Path(marker.read_text(encoding="utf-8"))
        assert abandoned.exists()
        candidate_records = json.loads(abandoned.read_text(encoding="utf-8"))
        assert candidate_records[-1]["event"] == "INTERRUPTED_CANDIDATE"
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


def test_invalid_existing_chain_rejects_new_event_without_rewriting_history(isolated_audit):
    _, log_file = isolated_audit
    log_file.write_text(json.dumps([{"event_id": 1, "record_hash": "broken"}]), encoding="utf-8")
    previous_bytes = log_file.read_bytes()
    with pytest.raises(ValueError, match="Audit chain is invalid"):
        chain_of_custody.add_audit_event("REJECTED")
    assert log_file.read_bytes() == previous_bytes


def test_checkpoint_verification_remains_compatible_with_atomic_audit_appends(
        isolated_audit, monkeypatch, tmp_path):
    database_dir, _ = isolated_audit
    private_key = Ed25519PrivateKey.generate()  # Isolated temporary test key only.
    private_path = tmp_path / "isolated_private.pem"
    public_path = tmp_path / "isolated_public.pem"
    private_path.write_bytes(private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ))
    public_path.write_bytes(private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ))
    monkeypatch.setattr(digital_signature, "PRIVATE_KEY_FILE", str(private_path))
    monkeypatch.setattr(digital_signature, "PUBLIC_KEY_FILE", str(public_path))
    checkpoint_file = database_dir / "audit_checkpoint.json"
    monkeypatch.setattr(audit_checkpoint, "CHECKPOINT_FILE", str(checkpoint_file))

    chain_of_custody.add_audit_event("CHECKPOINT_BASE", 17, "isolated checkpoint base")
    assert audit_checkpoint.create_audit_checkpoint() is True
    original_checkpoint = checkpoint_file.read_bytes()
    assert audit_checkpoint.verify_audit_checkpoint() is True

    chain_of_custody.add_audit_event("AFTER_CHECKPOINT", 18, "new append preserves checkpoint prefix")
    assert audit_checkpoint.verify_audit_checkpoint() is True
    assert checkpoint_file.read_bytes() == original_checkpoint
