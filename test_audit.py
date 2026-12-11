
from security.chain_of_custody import verify_audit_chain

print("===== TRUSTVAULT AUDIT TEST =====")

print("\nTESTING AUDIT CHAIN")

result = verify_audit_chain()

if result:
    print("\nRESULT: PASS")
    print("Audit records are valid.")
else:
    print("\nRESULT: FAIL")
    print("Audit integrity verification failed.")

print("\n===== AUDIT TEST COMPLETED =====")
