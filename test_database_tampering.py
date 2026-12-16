
import os

from app import app, BASE_DIR
from integrity.verification import register_evidence
from database.database import get_connection


# =====================================
# CONFIGURATION
# =====================================

SAMPLE_VIDEO = os.path.join(BASE_DIR, "sample.mp4")
REPORT_FOLDER = os.path.join(BASE_DIR, "reports")

EVIDENCE_ID = None
original_record = None


# =====================================
# DATABASE TAMPERING TEST
# =====================================

def run_test():

    global EVIDENCE_ID, original_record

    print("===== DATABASE TAMPERING TEST =====")

    if not os.path.isfile(SAMPLE_VIDEO):
        print("ERROR: sample.mp4 not found in project folder.")
        return

    os.makedirs(REPORT_FOLDER, exist_ok=True)

    # Record existing reports before the test
    old_reports = set(
        name for name in os.listdir(REPORT_FOLDER)
        if name.lower().endswith(".pdf")
    )

    connection = None

    try:

        # Register fresh evidence
        EVIDENCE_ID = register_evidence(SAMPLE_VIDEO)

        if EVIDENCE_ID is None:
            print("ERROR: Evidence registration failed.")
            return

        connection = get_connection()
        cursor = connection.cursor()

        # Store original database values
        cursor.execute("""
            SELECT filename, sha256_hash, digital_signature
            FROM evidence
            WHERE id = ?
        """, (EVIDENCE_ID,))

        original_record = cursor.fetchone()

        if original_record is None:
            print("ERROR: Evidence record not found.")
            return

        print("\nOriginal evidence registered.")
        print("Evidence ID:", EVIDENCE_ID)

        # Modify the stored hash temporarily
        cursor.execute("""
            UPDATE evidence
            SET sha256_hash = ?
            WHERE id = ?
        """, ("0" * 64, EVIDENCE_ID))

        connection.commit()
        connection.close()
        connection = None

        print("\nDATABASE RECORD MODIFIED")
        print("Testing through Flask verification route...")

        # Submit the original video through Flask
        client = app.test_client()

        with open(SAMPLE_VIDEO, "rb") as video_file:

            response = client.post(
                f"/verify/{EVIDENCE_ID}",
                data={
                    "video": (
                        video_file,
                        "sample.mp4"
                    )
                },
                content_type="multipart/form-data"
            )

        page = response.get_data(as_text=True)

        print("\n===== FLASK VERIFICATION RESULT =====")
        print("HTTP Status:", response.status_code)

        if (
            response.status_code == 200
            and "Digital Signature: INVALID" in page
        ):
            print("PASS: Invalid digital signature detected.")
            print("PASS: Database tampering detected.")
        else:
            print("FAIL: Expected signature failure was not detected.")
            print(page)

        # Check whether a new PDF was generated
        print("\n===== PDF REPORT CHECK =====")

        new_reports = [
            name for name in os.listdir(REPORT_FOLDER)
            if name.lower().endswith(".pdf")
            and name not in old_reports
        ]

        if new_reports:

            latest_report = max(
                new_reports,
                key=lambda name: os.path.getmtime(
                    os.path.join(REPORT_FOLDER, name)
                )
            )

            print("PASS: PDF report generated.")
            print("Report:", latest_report)

        else:
            print("FAIL: No new PDF report found.")

    except Exception as error:

        print("\nTEST ERROR:", error)

    finally:

        # Restore original database record
        print("\n===== DATABASE RESTORATION =====")

        if connection is not None:
            connection.close()

        if EVIDENCE_ID is not None and original_record is not None:

            restore_connection = get_connection()

            try:
                restore_cursor = restore_connection.cursor()

                filename, original_hash, original_signature = original_record

                restore_cursor.execute("""
                    UPDATE evidence
                    SET filename = ?,
                        sha256_hash = ?,
                        digital_signature = ?
                    WHERE id = ?
                """, (
                    filename,
                    original_hash,
                    original_signature,
                    EVIDENCE_ID
                ))

                restore_connection.commit()

                print("Original database record restored.")

            finally:
                restore_connection.close()

        print("\n===== TEST COMPLETED =====")


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":
    run_test()

