
from integrity.verification import (
    register_evidence,
    verify_evidence
)

import shutil

print("===== TRUSTVAULT TAMPERING TEST =====")

# Register original video
evidence_id = register_evidence("sample.mp4")

if evidence_id is not None:

    print("\nTEST 1: ORIGINAL VIDEO")
    verify_evidence(evidence_id, "sample.mp4")

    # Create a different file by appending test bytes
    shutil.copyfile("sample.mp4", "modified_video.mp4")

    with open("modified_video.mp4", "ab") as file:
        file.write(b"TRUSTVAULT_TEST_CHANGE")

    print("\nTEST 2: MODIFIED VIDEO")
    verify_evidence(evidence_id, "modified_video.mp4")

print("\n===== TAMPERING TEST FINISHED =====")
