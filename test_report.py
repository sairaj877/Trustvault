
from reports.report_generator import generate_verification_report

sample_data = {
    "evidence_id": 101,
    "registered_filename": "sample.mp4",
    "submitted_filename": "sample.mp4",
    "registered_hash": "abc123def456",
    "submitted_hash": "abc123def456",
    "signature_status": "VALID",
    "integrity_status": "VERIFIED",
    "verification_status": "INTEGRITY VERIFIED",
    "verified_at": "2026-12-12T18:00:00+00:00"
}

report_path = generate_verification_report(sample_data)

print("PDF TEST COMPLETED")
print("Generated file:", report_path)

