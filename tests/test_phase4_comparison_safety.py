import csv

import pytest

from video_analysis import cross_camera_analysis, regional_cross_camera_analysis as regional
from video_analysis.comparison_safety import create_pair_run_dir, validate_camera_pair


def test_only_two_camera_pairs_are_accepted():
    assert validate_camera_pair(r'C:\videos\ABC_1.mp4', r'C:\videos\ABC_2.mp4') == 'ABC_1_vs_ABC_2'
    assert validate_camera_pair('XYZ_2.mp4', 'XYZ_1.mp4') == 'XYZ_1_vs_XYZ_2'
    with pytest.raises(ValueError):
        validate_camera_pair('ABC_1.mp4', 'XYZ_2.mp4')
    with pytest.raises(ValueError):
        validate_camera_pair('ABC_1.mp4', 'ABC_1.mp4')
    with pytest.raises(ValueError):
        validate_camera_pair('cameraA.mp4', 'cameraB.mp4')


def test_result_directories_are_unique_and_pair_scoped(tmp_path):
    abc = create_pair_run_dir(tmp_path, 'ABC_1', 'ABC_2')
    xyz = create_pair_run_dir(tmp_path, 'XYZ_1', 'XYZ_2')
    abc_again = create_pair_run_dir(tmp_path, 'ABC_2', 'ABC_1')

    assert abc.parent.name == 'ABC_1_vs_ABC_2'
    assert xyz.parent.name == 'XYZ_1_vs_XYZ_2'
    assert abc != abc_again
    assert abc.exists() and xyz.exists()


def test_all_to_all_runner_rejects_cross_pair_before_processing():
    with pytest.raises(ValueError):
        regional.regional_cross_camera_comparison__run_camera_pair(
            'ABC_1', 'XYZ_2', {}, {}, None
        )


def _aggregate_row(region='Upper Left', start='0', end='2'):
    return {
        'Transition': '1', 'Start Time Seconds': start, 'End Time Seconds': end,
        'Region': region, 'Track Observations': '3', 'Unique Tracks': '2',
        'Inlier Observations': '2', 'Elevated Residual Observations': '1',
        'Repeated Elevated Tracks': '0', 'RANSAC Inlier Ratio': '0.8',
        'Average Residual Pixels': '1.2', 'Absolute Brightness Difference': '2.0',
        'Signed Brightness Difference': '0.5', 'Tracking Reliability': 'HIGH',
    }


def test_aggregate_comparison_accepts_partial_regions_and_reports_gaps():
    result = regional.cross_camera_regional_comparison__aggregate_dataset(
        'fixture', [_aggregate_row()]
    )[0]

    assert result['Available Regions'] == 1
    assert 'Upper Centre' in result['Missing Regions']
    assert result['Reliable Regions'] == 1


def test_all_to_all_loader_accepts_partial_region_file(tmp_path):
    fields = ['Start Time Seconds', 'Region', 'Tracking Reliability'] + [
        info['column'] for info in regional.regional_cross_camera_comparison__METRICS.values()
    ]
    path = tmp_path / 'regional_time_series.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            'Start Time Seconds': '0', 'Region': 'Upper Left', 'Tracking Reliability': 'HIGH',
            **{info['column']: '1.0' for info in regional.regional_cross_camera_comparison__METRICS.values()},
        })

    result = regional.regional_cross_camera_comparison__load_camera_data('ABC_1', tmp_path)

    assert list(result) == ['Upper Left']
    assert len(result['Upper Left']) == 1


def test_all_to_all_loader_retains_missing_metric_as_unavailable(tmp_path):
    fields = ['Start Time Seconds', 'Region', 'Tracking Reliability'] + [
        info['column'] for info in regional.regional_cross_camera_comparison__METRICS.values()
    ]
    path = tmp_path / 'regional_time_series.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({'Start Time Seconds': '0', 'Region': 'Upper Left', 'Tracking Reliability': 'HIGH'})

    result = regional.regional_cross_camera_comparison__load_camera_data('ABC_1', tmp_path)
    first_metric_column = next(iter(regional.regional_cross_camera_comparison__METRICS.values()))['column']

    assert result['Upper Left'][0.0][first_metric_column] is None


def test_region_pair_with_missing_values_is_insufficient_not_crashing():
    metric_name, metric_info = next(iter(regional.regional_cross_camera_comparison__METRICS.items()))
    result = regional.regional_cross_camera_comparison__compare_region_pair(
        {'Upper Left': {0.0: {'weight': 1.0, metric_info['column']: None}}},
        {'Upper Centre': {0.0: {'weight': 1.0, metric_info['column']: 2.0}}},
        'Upper Left', 'Upper Centre', metric_name, metric_info['column'],
    )

    assert result[15]['overlap'] == 0
    assert result[15]['correlation'] is None


def test_activity_offset_evaluation_preserves_overlap_and_user_offset_provenance():
    import numpy as np

    values = np.arange(24, dtype=float)
    first = {'activity': values, 'slots': np.arange(24), 'sample_start_seconds': 3.0,
             'sample_interval': 0.5}
    second = {'activity': values, 'slots': np.arange(24), 'sample_start_seconds': 5.0,
              'sample_interval': 0.5}

    rows = cross_camera_analysis.cross_camera_temporal_activity__evaluate_offsets(first, second, 1.0)
    zero_lag = next(row for row in rows if row['lag_from_sample_windows_seconds'] == 0)

    assert zero_lag['offset_seconds'] == 2.0
    assert zero_lag['overlap_samples'] == 24
    assert zero_lag['correlation'] == pytest.approx(1.0)


def test_activity_offset_evaluation_reports_insufficient_overlap():
    import numpy as np

    slots = np.arange(24)
    values = np.arange(24, dtype=float)
    first = {'activity': values, 'slots': slots, 'sample_start_seconds': 0.0, 'sample_interval': 0.5}
    keep = slots[5:]
    second = {'activity': values[5:], 'slots': keep, 'sample_start_seconds': 0.0, 'sample_interval': 0.5}

    rows = cross_camera_analysis.cross_camera_temporal_activity__evaluate_offsets(first, second, 0)

    assert rows[0]['overlap_samples'] == 19
    assert rows[0]['correlation'] is None
    assert rows[0]['status'] == 'INSUFFICIENT DATA OR VARIATION'
