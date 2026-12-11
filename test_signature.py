
from security.digital_signature import (
    generate_keys,
    sign_record,
    verify_signature
)

print("===== TRUSTVAULT SIGNATURE TEST =====")

# Generate keys
generate_keys()

# Example registration record
record = {
    "evidence_id": 1,
    "filename": "sample.mp4",
    "sha256": "example_hash_123",
    "project": "TRUSTVAULT"
}

# Sign record
signature = sign_record(record)

print("\nRECORD SIGNED SUCCESSFULLY")
print("Signature:", signature)

# Verify original record
print("\nTEST 1: ORIGINAL RECORD")

if verify_signature(record, signature):
    print("SIGNATURE VERIFIED")
else:
    print("SIGNATURE INVALID")

# Modify registration record
modified_record = record.copy()
modified_record["filename"] = "changed.mp4"

print("\nTEST 2: MODIFIED RECORD")

if verify_signature(modified_record, signature):
    print("SIGNATURE VERIFIED")
else:
    print("SIGNATURE INVALID - MODIFICATION DETECTED")

print("\n===== TEST COMPLETED =====")
