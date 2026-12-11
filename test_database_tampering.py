
from integrity.verification import register_evidence, verify_evidence
from database.database import get_connection

print("===== DATABASE TAMPERING TEST =====")

# Register a fresh evidence record
evidence_id = register_evidence("sample.mp4")

connection = get_connection()
cursor = connection.cursor()

try:
    # Store the original database values
    cursor.execute(
        """
        SELECT filename, sha256_hash, digital_signature
        FROM evidence
        WHERE id = ?
        """,
        (evidence_id,)
    )

    original_record = cursor.fetchone()

    filename, original_hash, original_signature = original_record

    # Change the stored hash temporarily
    cursor.execute(
        """
        UPDATE evidence
        SET sha256_hash = ?
        WHERE id = ?
        """,
        ("0" * 64, evidence_id)
    )

    connection.commit()

    print("\nTEST: MODIFIED DATABASE HASH")

    result = verify_evidence(evidence_id, "sample.mp4")

    if result is False:
        print("\nPASS: Database modification detected.")
    else:
        print("\nFAIL: Database modification was not detected.")

finally:
    # Restore the original database record
    cursor.execute(
        """
        UPDATE evidence
        SET filename = ?, sha256_hash = ?, digital_signature = ?
        WHERE id = ?
        """,
        (filename, original_hash, original_signature, evidence_id)
    )

    connection.commit()
    connection.close()

print("\nOriginal database record restored.")
print("===== TEST COMPLETED =====")
