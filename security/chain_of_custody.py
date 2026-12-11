
import json
import hashlib
import os
from datetime import datetime, timezone


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_DIR = os.path.join(BASE_DIR, "database")

LOG_FILE = os.path.join(
    DATABASE_DIR,
    "audit_log.json"
)

GENESIS_HASH = "GENESIS"


# =====================================
# HASH GENERATION
# =====================================

def calculate_hash(data):

    encoded = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# =====================================
# READ AUDIT LOGS
# =====================================

def load_audit_logs():

    if not os.path.exists(LOG_FILE):
        return []

    with open(LOG_FILE, "r", encoding="utf-8") as file:

        logs = json.load(file)

    if not isinstance(logs, list):
        raise ValueError("Invalid audit log format")

    return logs


# =====================================
# INTERNAL CHAIN VALIDATION
# =====================================

def _verify_records(logs):

    previous_hash = GENESIS_HASH

    for index, record in enumerate(logs):

        if not isinstance(record, dict):
            return False

        required_fields = {
            "event_id",
            "timestamp",
            "event",
            "evidence_id",
            "details",
            "previous_hash",
            "record_hash"
        }

        if not required_fields.issubset(record.keys()):
            return False

        # Check event sequence

        if record["event_id"] != index + 1:
            return False

        # Check previous record connection

        if record["previous_hash"] != previous_hash:
            return False

        # Recalculate current record hash

        data = {
            key: value
            for key, value in record.items()
            if key != "record_hash"
        }

        calculated_hash = calculate_hash(data)

        # Compare stored and calculated hashes

        if record["record_hash"] != calculated_hash:
            return False

        previous_hash = record["record_hash"]

    return True


# =====================================
# ADD AUDIT EVENT
# =====================================

def add_audit_event(event, evidence_id=None, details=""):

    os.makedirs(DATABASE_DIR, exist_ok=True)

    logs = load_audit_logs()

    # Never append to an already corrupted chain

    if not _verify_records(logs):
        raise ValueError(
            "Audit chain is invalid. New event rejected."
        )

    previous_hash = (
        logs[-1]["record_hash"]
        if logs
        else GENESIS_HASH
    )

    record = {

        "event_id": len(logs) + 1,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "event": event,

        "evidence_id": evidence_id,

        "details": details,

        "previous_hash": previous_hash
    }

    # Generate record hash

    record["record_hash"] = calculate_hash(record)

    logs.append(record)

    # Save updated audit log

    with open(LOG_FILE, "w", encoding="utf-8") as file:

        json.dump(
            logs,
            file,
            indent=4
        )

    print("AUDIT EVENT RECORDED")
    print("Event ID:", record["event_id"])
    print("Record Hash:", record["record_hash"])

    return record["event_id"]


# =====================================
# VERIFY AUDIT CHAIN
# =====================================

def verify_audit_chain():

    try:

        if not os.path.exists(LOG_FILE):

            print("NO AUDIT LOG FOUND")
            return False

        logs = load_audit_logs()

        if not logs:

            print("AUDIT LOG IS EMPTY")
            return False

        if not _verify_records(logs):

            print("AUDIT CHAIN INVALID OR MODIFIED")
            return False

        print("AUDIT CHAIN VERIFIED")
        print("Total Records:", len(logs))

        return True

    except (OSError, ValueError, json.JSONDecodeError):

        print("AUDIT LOG COULD NOT BE VERIFIED")
        return False
