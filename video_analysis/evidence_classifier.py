"""Conservative interpretation of saved cross-camera evidence.

The classifier counts activity/motion, feature sequence, and regional analysis
as three evidence families. Metrics within regional analysis are correlated and
never become separate evidence votes. Regional offsets must agree with one
another and with both SIFT and motion offsets within the configured tolerance.
"""

from math import isfinite


CLASSIFICATIONS = (
    "STRONG MULTI-METRIC SUPPORT",
    "MODERATE SUPPORT",
    "WEAK SUPPORT",
    "INCONCLUSIVE",
    "INSUFFICIENT DATA",
)

# Operational evidence gates, not probabilities or statistical confidence.
MIN_ACTIVITY_SAMPLES = 20
MIN_ACTIVITY_CORRELATION = 0.70
MIN_SIFT_SUPPORTING_PAIRS = 5
MIN_SIFT_SEQUENCE = 3
MIN_USABLE_SIFT_PAIRS_FOR_DATA = 2
MIN_USABLE_SIFT_SEQUENCE_FOR_DATA = 2
MIN_OVERLAP = 10
MIN_AGGREGATE_STABLE_RECORDS = 2
MIN_ALL_TO_ALL_STABLE_RECORDS = 4
MAX_OFFSET_DISAGREEMENT_SECONDS = 4
MIN_REGIONS = 6


def _number(value):
    try:
        value = float(value)
        return value if isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _valid_measurement(row):
    """A regional record is usable only with correlation, offset and overlap."""
    if not isinstance(row, dict):
        return False
    correlation = _number(row.get("correlation"))
    offset = _number(row.get("offset"))
    overlap = _number(row.get("overlap"))
    return correlation is not None and offset is not None and overlap is not None and overlap >= MIN_OVERLAP


def _aggregate_records(evidence):
    """Read full aggregate records; legacy offsets alone cannot establish support."""
    records = evidence.get("aggregate_results")
    if records is not None:
        return [row for row in records if isinstance(row, dict)]
    # Retain offset consistency checking for callers with the older field, but
    # do not treat offsets without per-metric correlation and overlap as data.
    return []


def _regional_offsets_consistent(evidence, aggregate_records, sift_offset, motion_offset):
    """Require every supplied usable aggregate offset to agree with both methods.

    A missing SIFT or motion offset, no aggregate offset, incomplete aggregate
    rows, or any pairwise spread above four seconds fails this support gate.
    Multiple regional metric offsets still count as only one regional family.
    """
    raw_offsets = evidence.get("aggregate_offsets")
    if raw_offsets is None:
        raw_offsets = [row.get("offset") for row in aggregate_records]
    aggregate_offsets = [_number(value) for value in raw_offsets]
    aggregate_offsets = [value for value in aggregate_offsets if value is not None]
    complete_rows = bool(aggregate_records) and all(_valid_measurement(row) for row in aggregate_records)
    if not complete_rows or not aggregate_offsets or sift_offset is None or motion_offset is None:
        return False, aggregate_offsets
    combined = aggregate_offsets + [sift_offset, motion_offset]
    consistent = max(combined) - min(combined) <= MAX_OFFSET_DISAGREEMENT_SECONDS
    return consistent, aggregate_offsets


def classify_pair(evidence):
    """Return a conservative label and reasons from saved evidence.

    Regional input fields:
      ``aggregate_results`` is a list of records with ``correlation``,
      ``offset``, ``overlap``, and optional ``classification``.
      ``all_to_all_rows`` is a list with the same numeric fields plus
      ``classification`` and ``neighbour_support``. A stable all-to-all result
      contributes only if it has usable correlation/offset, overlap >= 10, and
      neighboring-offset support. ``aggregate_offsets`` remains accepted for
      consistency diagnostics, but offsets alone cannot qualify regional data.

    Missing records and missing measurements are not inferred from pair counts.
    """
    evidence = evidence or {}
    reasons = []
    activity_samples = _number(evidence.get("activity_samples")) or 0
    activity_corr = _number(evidence.get("activity_correlation"))
    motion_corr = _number(evidence.get("motion_correlation"))
    motion_offset = _number(evidence.get("motion_offset"))
    sift_offset = _number(evidence.get("sift_offset"))
    sift_pairs = _number(evidence.get("sift_supporting_pairs")) or 0
    sift_sequence = _number(evidence.get("sift_longest_sequence")) or 0
    aggregate_records = _aggregate_records(evidence)
    aggregate_usable = [row for row in aggregate_records if _valid_measurement(row)]
    all_rows = [row for row in (evidence.get("all_to_all_rows") or []) if isinstance(row, dict)]
    all_usable = [row for row in all_rows if _valid_measurement(row)]
    stable_all = [
        row for row in all_usable
        if str(row.get("classification", "")).upper() == "STRONG STABLE PATTERN"
        and str(row.get("neighbour_support", "")).lower() in {"true", "supported", "yes"}
    ]
    regions = _number(evidence.get("region_count")) or 0
    pair_count = _number(evidence.get("regional_pair_count")) or 0

    activity_supported = (
        activity_samples >= MIN_ACTIVITY_SAMPLES
        and ((activity_corr is not None and activity_corr >= MIN_ACTIVITY_CORRELATION)
             or (motion_corr is not None and motion_corr >= MIN_ACTIVITY_CORRELATION))
    )
    feature_supported = (
        sift_offset is not None and sift_pairs >= MIN_SIFT_SUPPORTING_PAIRS
        and sift_sequence >= MIN_SIFT_SEQUENCE
    )
    regional_offsets_consistent, aggregate_offsets = _regional_offsets_consistent(
        evidence, aggregate_records, sift_offset, motion_offset
    )
    stable_aggregate = sum(
        _valid_measurement(row)
        and str(row.get("classification", "")).upper() == "STRONG STABLE PATTERN"
        for row in aggregate_records
    )
    aggregate_regional_support = (
        regions >= MIN_REGIONS
        and len(aggregate_records) >= MIN_AGGREGATE_STABLE_RECORDS
        and len(aggregate_usable) == len(aggregate_records)
        and stable_aggregate >= MIN_AGGREGATE_STABLE_RECORDS
    )
    all_to_all_regional_support = (
        regions >= MIN_REGIONS
        and len(stable_all) >= MIN_ALL_TO_ALL_STABLE_RECORDS
    )
    regional_supported = (
        regional_offsets_consistent
        and (aggregate_regional_support or all_to_all_regional_support)
    )

    sift_data_usable = (
        sift_offset is not None
        and sift_pairs >= MIN_USABLE_SIFT_PAIRS_FOR_DATA
        and sift_sequence >= MIN_USABLE_SIFT_SEQUENCE_FOR_DATA
    )
    motion_data_usable = (
        motion_corr is not None and motion_offset is not None
        and (_number(evidence.get("motion_supporting_pairs")) or 0) >= 2
    )
    activity_data_usable = activity_samples >= MIN_ACTIVITY_SAMPLES and activity_corr is not None
    regional_data_usable = bool(aggregate_usable) or len(all_usable) >= 2
    enough_data = activity_data_usable or sift_data_usable or motion_data_usable or regional_data_usable

    offsets = [value for value in (sift_offset, motion_offset) if value is not None]
    method_offsets_consistent = (
        len(offsets) == 2
        and max(offsets) - min(offsets) <= MAX_OFFSET_DISAGREEMENT_SECONDS
    )
    families = sum((activity_supported, feature_supported, regional_supported))

    if not enough_data:
        label = "INSUFFICIENT DATA"
        reasons.append("No method supplied enough valid measurements; record or region counts alone do not qualify as evidence.")
    elif families >= 3 and method_offsets_consistent and regional_offsets_consistent and str(evidence.get("timestamp_reliability", "")).upper() in {"VERIFIED", "USER_VERIFIED"}:
        label = "STRONG MULTI-METRIC SUPPORT"
        reasons.append("Three evidence families, complete regional offset agreement, method offset agreement, and a verified timestamp anchor meet the conservative rules.")
    elif families >= 3 and method_offsets_consistent and regional_offsets_consistent:
        label = "MODERATE SUPPORT"
        reasons.append("Three evidence families and complete regional offset agreement are present, but there is no verified timestamp anchor.")
    elif families >= 2 and method_offsets_consistent and regional_offsets_consistent:
        label = "WEAK SUPPORT"
        reasons.append("Two evidence families agree across SIFT, motion, and usable regional offsets, but the full support requirements are not met.")
    else:
        label = "INCONCLUSIVE"
        reasons.append("Evidence is missing, insufficiently stable, or does not converge across methods.")

    if pair_count >= 81 and not all_usable:
        reasons.append("All-to-all pair coverage exists, but no all-to-all rows have valid correlation, offset, and minimum overlap.")
    if sift_pairs == 1:
        reasons.append("One SIFT supporting pair is treated as an isolated observation, not usable sequence evidence.")
    if aggregate_records and len(aggregate_usable) != len(aggregate_records):
        reasons.append("Some aggregate records lack valid correlation, offset, or minimum overlap and were excluded.")
    if all_rows and len(all_usable) != len(all_rows):
        reasons.append("Some all-to-all records lack valid correlation, offset, or minimum overlap and were excluded.")
    if stable_all and len(stable_all) < MIN_ALL_TO_ALL_STABLE_RECORDS:
        reasons.append("Overlap-qualified stable all-to-all rows are below the required four.")
    if aggregate_offsets and not regional_offsets_consistent:
        reasons.append("Usable aggregate regional offsets are missing, incomplete, or conflict with each other or SIFT/motion by more than four seconds.")
    if not method_offsets_consistent:
        reasons.append("SIFT and motion offsets are missing or disagree beyond the four-second rule.")
    if str(evidence.get("timestamp_reliability", "")).upper() not in {"VERIFIED", "USER_VERIFIED"}:
        reasons.append("Timestamp metadata is not a verified recording-time anchor.")

    return {
        "classification": label,
        "reasons": reasons,
        "supported_families": {
            "activity_motion": activity_supported,
            "feature_sequence": feature_supported,
            "regional": regional_supported,
        },
        "regional_offsets_consistent": regional_offsets_consistent,
        "usable_aggregate_offsets": aggregate_offsets,
        "usable_aggregate_records": len(aggregate_usable),
        "usable_all_to_all_records": len(all_usable),
        "overlap_qualified_stable_all_to_all_records": len(stable_all),
        "thresholds": {
            "minimum_activity_samples": MIN_ACTIVITY_SAMPLES,
            "minimum_correlation": MIN_ACTIVITY_CORRELATION,
            "minimum_sift_supporting_pairs": MIN_SIFT_SUPPORTING_PAIRS,
            "minimum_sift_sequence": MIN_SIFT_SEQUENCE,
            "minimum_usable_sift_pairs_for_data": MIN_USABLE_SIFT_PAIRS_FOR_DATA,
            "minimum_usable_sift_sequence_for_data": MIN_USABLE_SIFT_SEQUENCE_FOR_DATA,
            "minimum_overlap": MIN_OVERLAP,
            "minimum_aggregate_stable_records": MIN_AGGREGATE_STABLE_RECORDS,
            "minimum_all_to_all_stable_records": MIN_ALL_TO_ALL_STABLE_RECORDS,
            "maximum_offset_disagreement_seconds": MAX_OFFSET_DISAGREEMENT_SECONDS,
            "minimum_regions": MIN_REGIONS,
        },
    }
