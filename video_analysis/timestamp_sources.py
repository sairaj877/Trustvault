"""Timestamp parsing that preserves provenance and timezone uncertainty."""

from datetime import datetime, timezone


def describe_timestamp(value, source, *, user_timezone=None):
    """Return a provenance record; naive values are never silently made UTC."""
    record = {
        "original": value,
        "parsed": None,
        "timezone": None,
        "utc": None,
        "source": source,
        "reliability": "UNKNOWN",
        "recording_time_status": "UNKNOWN",
        "assumptions": [],
    }
    if value is None or not str(value).strip():
        return record

    raw = str(value).strip()
    try:
        parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw)
    except (TypeError, ValueError, OverflowError):
        record["reliability"] = "UNPARSEABLE"
        record["assumptions"].append("Timestamp string could not be parsed as ISO-8601.")
        return record

    record["parsed"] = parsed.isoformat()
    if parsed.tzinfo is None:
        record["timezone"] = "unspecified"
        if user_timezone is not None:
            try:
                parsed = parsed.replace(tzinfo=user_timezone)
                record["timezone"] = str(user_timezone)
                record["utc"] = parsed.astimezone(timezone.utc).isoformat()
                record["assumptions"].append("Timezone explicitly supplied by the user.")
            except (ValueError, OverflowError):
                record["assumptions"].append("Supplied timezone could not be applied.")
    else:
        record["timezone"] = str(parsed.tzinfo)
        try:
            record["utc"] = parsed.astimezone(timezone.utc).isoformat()
        except (ValueError, OverflowError):
            record["assumptions"].append("UTC conversion was not possible.")

    if source == "user_provided":
        record["reliability"] = "USER_ASSERTED"
        record["recording_time_status"] = "USER_ASSERTED_NOT_INDEPENDENTLY_VERIFIED"
    elif source == "embedded_metadata":
        record["reliability"] = "EMBEDDED_UNVERIFIED"
        record["assumptions"].append("Embedded timestamp may reflect export or processing time.")
    elif source.startswith("filesystem"):
        record["reliability"] = "FILESYSTEM_UNVERIFIED"
        record["assumptions"].append("Filesystem time may reflect copying, transfer, or modification.")
    else:
        record["reliability"] = "UNVERIFIED"
    return record

