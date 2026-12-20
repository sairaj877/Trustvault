import pytest

from video_analysis.comparison_report import (
    EXPECTED_REGIONS,
    build_all_to_all_matrix,
    canonical_region_label,
)


METRICS = [
    'Elevated Residual Observations', 'Repeated Elevated Tracks',
    'Absolute Brightness Difference', 'Signed Brightness Difference',
    'Average Residual Pixels', 'RANSAC Inlier Ratio',
]


def _rows(regions):
    rows = []
    for region_a in regions:
        for region_b in regions:
            for metric in METRICS:
                rows.append({
                    'camera_a': 'ABC_1', 'camera_b': 'ABC_2',
                    'camera_a_region': region_a, 'camera_b_region': region_b,
                    'metric': metric, 'best_correlation': '0.7',
                    'best_offset_seconds': '0', 'overlapping_intervals': '15',
                    'neighbour_support': 'False', 'classification': 'MODERATE - NOT STRONG',
                })
    return rows


def test_centre_alias_and_canonical_name_normalize_identically():
    assert canonical_region_label('Centre') == 'Middle Centre'
    assert canonical_region_label('Middle Centre') == 'Middle Centre'
    assert canonical_region_label('Upper Centre') == 'Upper Centre'


def test_report_matrix_canonicalizes_labels_and_covers_all_81_pairs():
    source_regions = sorted(EXPECTED_REGIONS - {'Middle Centre'}) + ['Centre']

    matrix, metrics = build_all_to_all_matrix(_rows(source_regions))

    assert len(matrix) == 81
    assert len(metrics) == 6
    assert ('Middle Centre', 'Middle Centre') in matrix
    assert all(len(results) == 6 for results in matrix.values())


def test_report_matrix_rejects_unexpected_region_label():
    source_regions = sorted(EXPECTED_REGIONS - {'Middle Centre'}) + ['Side Centre']

    with pytest.raises(ValueError, match='canonical nine regions'):
        build_all_to_all_matrix(_rows(source_regions))


def test_report_matrix_rejects_non_abc_camera_pairs():
    rows = _rows(sorted(EXPECTED_REGIONS))
    rows[0]['camera_b'] = 'XYZ_2'

    with pytest.raises(ValueError, match='different camera pair'):
        build_all_to_all_matrix(rows)
