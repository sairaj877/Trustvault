
import json

from security.chain_of_custody import LOG_FILE
from security.audit_checkpoint import verify_audit_checkpoint

print("===== TRUSTVAULT TAMPER TEST =====")

# Keep an exact backup of the original file
with open(LOG_FILE, "rb") as file:
    original_data = file.read()

try:
    # Load audit records
    logs = json.loads(original_data.decode("utf-8"))

    # Temporarily change the first checkpointed record
    logs[0]["details"] = "TEST TAMPERING"

    with open(LOG_FILE, "w", encoding="utf-8") as file:
        json.dump(logs, file, indent=4)

    print("\nTesting modified audit history...")

    result = verify_audit_checkpoint()

    if not result:
        print("\nRESULT: PASS")
        print("Tampering successfully detected.")
    else:
        print("\nRESULT: FAIL")
        print("Tampering was not detected.")

finally:
    # Restore the exact original audit file
    with open(LOG_FILE, "wb") as file:
        file.write(original_data)

    print("\nOriginal audit file restored.")

print("\n===== TEST COMPLETED =====")
