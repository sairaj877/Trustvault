import pytest

from video_analysis.evidence_classifier import classify_pair


def aggregate(offset=0, classification="STRONG STABLE PATTERN", overlap=12, correlation=0.8):
    return {"offset": offset, "correlation": correlation, "overlap": overlap,
            "classification": classification}


def all_row(offset=0, overlap=12, classification="STRONG STABLE PATTERN",
            neighbour_support=True, correlation=0.8):
    return {"offset": offset, "correlation": correlation, "overlap": overlap,
            "classification": classification, "neighbour_support": neighbour_support}


def full_evidence():
    aggs = [aggregate(), aggregate()]
    return {
        "activity_samples": 40, "activity_correlation": 0.8,
        "motion_correlation": 0.82, "motion_offset": 0,
        "motion_supporting_pairs": 20,
        "sift_supporting_pairs": 6, "sift_longest_sequence": 4, "sift_offset": 0,
        "aggregate_results": aggs, "aggregate_offsets": [0, 0],
        "all_to_all_rows": [all_row() for _ in range(4)],
        "regional_pair_count": 81, "region_count": 9,
        "timestamp_reliability": "VERIFIED",
    }


def test_strong_requires_multiple_families_complete_overlap_and_verified_timestamp():
    assert classify_pair(full_evidence())["classification"] == "STRONG MULTI-METRIC SUPPORT"


def test_conflicting_aggregate_regional_offsets_block_support():
    evidence = full_evidence()
    evidence["aggregate_results"] = [aggregate(0), aggregate(10)]
    evidence["aggregate_offsets"] = [0, 10]
    result = classify_pair(evidence)
    assert result["regional_offsets_consistent"] is False
    assert result["classification"] == "INCONCLUSIVE"


def test_missing_aggregate_offsets_block_regional_support():
    evidence = full_evidence()
    evidence["aggregate_offsets"] = []
    result = classify_pair(evidence)
    assert result["regional_offsets_consistent"] is False
    assert result["classification"] == "INCONCLUSIVE"


def test_aggregate_offsets_agree_with_each_other_but_conflict_with_visual_offsets():
    evidence = full_evidence()
    evidence["aggregate_results"] = [aggregate(10), aggregate(10)]
    evidence["aggregate_offsets"] = [10, 10]
    evidence["sift_offset"] = 0
    evidence["motion_offset"] = 0
    assert classify_pair(evidence)["classification"] == "INCONCLUSIVE"


def test_one_sift_pair_is_not_usable_sequence_data():
    result = classify_pair({
        "sift_supporting_pairs": 1, "sift_longest_sequence": 1,
        "sift_offset": 0, "regional_pair_count": 81,
    })
    assert result["classification"] == "INSUFFICIENT DATA"


def test_81_region_pairs_without_measurements_are_insufficient():
    assert classify_pair({"regional_pair_count": 81, "region_count": 9})["classification"] == "INSUFFICIENT DATA"


def test_stable_all_to_all_rows_below_minimum_overlap_do_not_support_region_family():
    result = classify_pair({
        "sift_offset": 0, "sift_supporting_pairs": 1,
        "motion_offset": 0, "motion_correlation": 0.9,
        "motion_supporting_pairs": 20, "activity_samples": 30,
        "activity_correlation": 0.8, "regional_pair_count": 81, "region_count": 9,
        "all_to_all_rows": [all_row(overlap=9) for _ in range(8)],
    })
    assert result["overlap_qualified_stable_all_to_all_records"] == 0
    assert result["supported_families"]["regional"] is False
    assert result["classification"] == "INCONCLUSIVE"


@pytest.mark.parametrize("missing_offset", ["sift_offset", "motion_offset"])
def test_missing_sift_or_motion_offset_blocks_positive_support(missing_offset):
    evidence = full_evidence()
    evidence.pop(missing_offset)
    assert classify_pair(evidence)["classification"] == "INCONCLUSIVE"


def test_missing_measurement_fields_are_excluded_not_inferred():
    evidence = full_evidence()
    evidence["aggregate_results"] = [aggregate(), {"offset": 0, "overlap": 12}]
    evidence["aggregate_offsets"] = [0, 0]
    result = classify_pair(evidence)
    assert result["usable_aggregate_records"] == 1
    assert result["supported_families"]["regional"] is False


def test_existing_abc_evidence_remains_inconclusive():
    evidence = {
        "activity_samples": 96, "activity_correlation": 0.8812,
        "motion_correlation": 0.9075, "motion_offset": 0, "motion_supporting_pairs": 24,
        "sift_supporting_pairs": 1, "sift_longest_sequence": 1, "sift_offset": 4,
        "aggregate_results": [
            aggregate(-8, "ISOLATED STRONG PEAK", 13, 0.796),
            aggregate(0, "ISOLATED STRONG PEAK", 16, 0.8902),
            aggregate(12, "NO STRONG CANDIDATE", 12, 0.512),
            aggregate(-6, "ISOLATED CANDIDATE", 14, 0.6168),
            aggregate(-8, "ISOLATED STRONG PEAK", 13, 0.7015),
        ],
        "aggregate_offsets": [-8, 0, 12, -6, -8],
        "all_to_all_rows": [], "regional_pair_count": 81, "region_count": 9,
    }
    assert classify_pair(evidence)["classification"] == "INCONCLUSIVE"


def test_existing_xyz_evidence_is_reduced_to_inconclusive_for_offset_conflict():
    evidence = {
        "activity_samples": 88, "activity_correlation": 0.8415,
        "motion_correlation": 0.9181, "motion_offset": 0, "motion_supporting_pairs": 22,
        "sift_supporting_pairs": 4, "sift_longest_sequence": 3, "sift_offset": -2,
        "aggregate_results": [
            aggregate(10, "STRONG STABLE PATTERN", 10, 0.9662),
            aggregate(0, "STRONG STABLE PATTERN", 14, 0.9206),
            aggregate(8, "ISOLATED STRONG PEAK", 11, 0.7965),
            aggregate(-10, "ISOLATED STRONG PEAK", 13, 0.7014),
            aggregate(8, "STRONG STABLE PATTERN", 11, 0.8183),
        ],
        "aggregate_offsets": [10, 0, 8, -10, 8],
        "all_to_all_rows": [all_row(offset=8, classification="STRONG STABLE PATTERN") for _ in range(3)],
        "regional_pair_count": 81, "region_count": 9,
    }
    assert classify_pair(evidence)["classification"] == "INCONCLUSIVE"
