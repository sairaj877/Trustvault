
import os
from datetime import datetime, timezone

from integrity.hashing import calculate_sha256
from database.database import get_connection, initialize_database

from security.digital_signature import (
    sign_record,
    verify_signature
)


# =====================================
# REGISTER EVIDENCE
# =====================================

def register_evidence(file_path):

    if not os.path.isfile(file_path):
        print("ERROR: File not found")
        return None

    filename = os.path.basename(file_path)
    file_hash = calculate_sha256(file_path)

    initialize_database()

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO evidence (filename, sha256_hash)
            VALUES (?, ?)
            """,
            (filename, file_hash)
        )

        evidence_id = cursor.lastrowid

        record = {
            "evidence_id": evidence_id,
            "filename": filename,
            "sha256_hash": file_hash
        }

        signature = sign_record(record)

        cursor.execute(
            """
            UPDATE evidence
            SET digital_signature = ?
            WHERE id = ?
            """,
            (signature, evidence_id)
        )

        connection.commit()

        print("\nEVIDENCE REGISTERED SUCCESSFULLY")
        print("Evidence ID:", evidence_id)
        print("Filename:", filename)
        print("SHA-256:", file_hash)
        print("DIGITAL SIGNATURE CREATED")

        return evidence_id

    except Exception:

        connection.rollback()
        print("ERROR: Evidence registration or signing failed.")
        raise

    finally:
        connection.close()


# =====================================
# DETAILED EVIDENCE VERIFICATION
# =====================================

def verify_evidence_detailed(evidence_id, submitted_file):

    report_data = {
        "evidence_id": evidence_id,
        "registered_filename": None,
        "submitted_filename": os.path.basename(submitted_file),
        "registered_hash": None,
        "submitted_hash": None,
        "signature_status": "NOT CHECKED",
        "integrity_status": "NOT VERIFIED",
        "verification_status": "FAILED",
        "verified_at": datetime.now(timezone.utc).isoformat()
    }

    # Check submitted file
    if not os.path.isfile(submitted_file):

        report_data["verification_status"] = "SUBMITTED FILE NOT FOUND"
        print("ERROR: Submitted file not found")

        return report_data

    # Retrieve evidence record
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT filename, sha256_hash, digital_signature
            FROM evidence
            WHERE id = ?
            """,
            (evidence_id,)
        )

        result = cursor.fetchone()

    finally:
        connection.close()

    if result is None:

        report_data["verification_status"] = "EVIDENCE ID NOT FOUND"
        print("ERROR: Evidence ID not found")

        return report_data

    filename, registered_hash, signature = result

    report_data["registered_filename"] = filename
    report_data["registered_hash"] = registered_hash

    # Reconstruct signed evidence record
    record = {
        "evidence_id": evidence_id,
        "filename": filename,
        "sha256_hash": registered_hash
    }

    # Verify digital signature
    if not signature:

        report_data["signature_status"] = "UNSIGNED - LEGACY RECORD"

        print("WARNING: This is an older unsigned evidence record.")

    else:

        if not verify_signature(record, signature):

            report_data["signature_status"] = "INVALID"

            report_data["verification_status"] = "DIGITAL SIGNATURE INVALID"

            print("DIGITAL SIGNATURE INVALID")
            print("Evidence record modification detected.")

            return report_data

        report_data["signature_status"] = "VALID"

        print("DIGITAL SIGNATURE VERIFIED")

    # Calculate submitted file hash
    submitted_hash = calculate_sha256(submitted_file)

    report_data["submitted_hash"] = submitted_hash

    # Compare hashes
    if registered_hash == submitted_hash:

        report_data["integrity_status"] = "VERIFIED"
        report_data["verification_status"] = "INTEGRITY VERIFIED"

        print("\nINTEGRITY VERIFIED")
        print("Submitted file matches registered version.")

    else:

        report_data["integrity_status"] = "MISMATCH"
        report_data["verification_status"] = "INTEGRITY MISMATCH"

        print("\nINTEGRITY MISMATCH")
        print("Submitted file differs from registered version.")

    return report_data


# =====================================
# ORIGINAL VERIFICATION FUNCTION
# BACKWARD COMPATIBILITY
# =====================================

def verify_evidence(evidence_id, submitted_file):

    result = verify_evidence_detailed(
        evidence_id,
        submitted_file
    )

    return result["verification_status"] == "INTEGRITY VERIFIED"
