
from security.chain_of_custody import (
    add_audit_event,
    load_audit_logs,
    verify_audit_chain
)


# =====================================
# COMMON AUDIT LOGGING
# =====================================

def log_activity(action, evidence_id=None, details=""):

    return add_audit_event(
        action,
        evidence_id,
        details
    )


# =====================================
# GET AUDIT LOGS
# =====================================

def get_audit_logs():

    return load_audit_logs()
