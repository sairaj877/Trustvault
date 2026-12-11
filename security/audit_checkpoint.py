
import json
import os
from datetime import datetime, timezone

from security.chain_of_custody import (
    DATABASE_DIR,
    load_audit_logs,
    _verify_records
)

from security.digital_signature import (
    sign_record,
    verify_signature
)


# =====================================
# CHECKPOINT CONFIGURATION
# =====================================

CHECKPOINT_FILE = os.path.join(
    DATABASE_DIR,
    "audit_checkpoint.json"
)


# =====================================
# SAVE CHECKPOINT
# =====================================

def save_checkpoint(checkpoint):

    os.makedirs(DATABASE_DIR, exist_ok=True)

    with open(
        CHECKPOINT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(checkpoint, file, indent=4)


# =====================================
# CREATE / SIGN CHECKPOINT
# =====================================

def create_audit_checkpoint():

    try:

        logs = load_audit_logs()

        if not logs or not _verify_records(logs):
            print("Cannot create checkpoint: Audit chain is invalid.")
            return False

        # Handle an existing checkpoint
        if os.path.exists(CHECKPOINT_FILE):

            with open(
                CHECKPOINT_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                checkpoint = json.load(file)

            # Do not replace an existing signature
            if "signature" in checkpoint:
                print("Signed checkpoint already exists.")
                return False

            # Validate the existing unsigned checkpoint
            count = checkpoint.get("total_records")

            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count <= 0
                or len(logs) < count
            ):
                print("Existing checkpoint is invalid.")
                return False

            checkpoint_record = logs[count - 1]

            if (
                checkpoint_record["event_id"]
                != checkpoint.get("last_event_id")
                or checkpoint_record["record_hash"]
                != checkpoint.get("latest_record_hash")
            ):
                print("Existing checkpoint does not match audit history.")
                return False

            print("Existing checkpoint validated.")

        else:

            # Create a new checkpoint
            latest_record = logs[-1]

            checkpoint = {
                "checkpoint_time": datetime.now(
                    timezone.utc
                ).isoformat(),

                "total_records": len(logs),

                "last_event_id": latest_record["event_id"],

                "latest_record_hash": latest_record["record_hash"]
            }

        # Sign all checkpoint fields
        signature = sign_record(checkpoint)

        checkpoint["signature"] = signature

        save_checkpoint(checkpoint)

        print("DIGITALLY SIGNED CHECKPOINT CREATED")
        print("Total Records:", checkpoint["total_records"])
        print("Latest Event ID:", checkpoint["last_event_id"])

        return True

    except (OSError, ValueError, KeyError, TypeError) as error:

        print("CHECKPOINT CREATION FAILED:", error)
        return False


# =====================================
# VERIFY SIGNED CHECKPOINT
# =====================================

def verify_audit_checkpoint():

    try:

        if not os.path.exists(CHECKPOINT_FILE):
            print("CHECKPOINT NOT FOUND")
            return False

        with open(
            CHECKPOINT_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            checkpoint = json.load(file)

        if not isinstance(checkpoint, dict):
            print("INVALID CHECKPOINT FORMAT")
            return False

        # Extract signature
        signature = checkpoint.get("signature")

        if not isinstance(signature, str):
            print("CHECKPOINT SIGNATURE MISSING")
            return False

        # Verify signature against checkpoint data
        checkpoint_data = {
            key: value
            for key, value in checkpoint.items()
            if key != "signature"
        }

        if not verify_signature(checkpoint_data, signature):
            print("CHECKPOINT SIGNATURE INVALID")
            return False

        print("CHECKPOINT DIGITAL SIGNATURE VERIFIED")

        # Load and verify audit history
        logs = load_audit_logs()

        if not logs or not _verify_records(logs):
            print("AUDIT CHAIN INVALID")
            return False

        checkpoint_count = checkpoint.get("total_records")

        if (
            not isinstance(checkpoint_count, int)
            or isinstance(checkpoint_count, bool)
            or checkpoint_count <= 0
        ):
            print("INVALID CHECKPOINT DATA")
            return False

        if len(logs) < checkpoint_count:
            print("AUDIT RECORDS MISSING")
            return False

        # Compare checkpoint with original audit record
        checkpoint_record = logs[checkpoint_count - 1]

        if (
            checkpoint_record["event_id"]
            != checkpoint.get("last_event_id")
        ):
            print("CHECKPOINT EVENT ID MISMATCH")
            return False

        if (
            checkpoint_record["record_hash"]
            != checkpoint.get("latest_record_hash")
        ):
            print("CHECKPOINT HASH MISMATCH")
            return False

        print("AUDIT CHECKPOINT VERIFIED")
        print("Checkpoint Records:", checkpoint_count)
        print("Current Records:", len(logs))

        return True

    except (OSError, ValueError, KeyError, TypeError) as error:

        print("CHECKPOINT VERIFICATION FAILED:", error)
        return False
