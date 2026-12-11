from security.audit_checkpoint import (
    create_audit_checkpoint,
    verify_audit_checkpoint
)

print("===== TRUSTVAULT CHECKPOINT TEST =====")

print("\n1. Creating checkpoint")
create_audit_checkpoint()

print("\n2. Verifying checkpoint")
result = verify_audit_checkpoint()

if result:
    print("\nRESULT: PASS")
else:
    print("\nRESULT: FAIL")

print("\n===== TEST COMPLETED =====")