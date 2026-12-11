
import json

from security.audit_checkpoint import (
    CHECKPOINT_FILE,
    verify_audit_checkpoint
)

print("===== CHECKPOINT SIGNATURE TAMPER TEST =====")

# Back up the exact original checkpoint
with open(CHECKPOINT_FILE, "rb") as file:
    original_data = file.read()

try:

    checkpoint = json.loads(
        original_data.decode("utf-8")
    )

    # Temporarily modify a signed field
    checkpoint["total_records"] += 1

    with open(
        CHECKPOINT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(checkpoint, file, indent=4)

    print("\nTEST: Modified checkpoint")

    result = verify_audit_checkpoint()

    if not result:
        print("\nRESULT: PASS")
        print("Checkpoint modification detected.")
    else:
        print("\nRESULT: FAIL")
        print("Checkpoint modification was not detected.")

finally:

    # Restore original checkpoint exactly
    with open(CHECKPOINT_FILE, "wb") as file:
        file.write(original_data)

    print("\nOriginal checkpoint restored.")

print("\nTEST: Verify restored checkpoint")

if verify_audit_checkpoint():
    print("RESTORATION: PASS")
else:
    print("RESTORATION: FAIL")

print("\n===== TEST COMPLETED =====")

