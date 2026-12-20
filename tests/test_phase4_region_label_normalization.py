import csv

import pytest

from video_analysis import regional_cross_camera_analysis as regional


def test_centre_and_middle_centre_share_one_canonical_label():
    assert regional.normalize_region_label('Centre') == 'Middle Centre'
    assert regional.normalize_region_label('Middle Centre') == 'Middle Centre'
    assert regional.normalize_region_label('Upper Centre') == 'Upper Centre'


def test_all_nine_expected_region_labels_are_recognized():
    labels = regional.validate_region_labels(
        'ABC_fixture', regional.cross_camera_regional_comparison__EXPECTED_REGION_NAMES
    )

    assert labels == set(regional.cross_camera_regional_comparison__EXPECTED_REGION_NAMES)
    assert len(labels) == 9


def test_unexpected_region_label_is_still_rejected():
    with pytest.raises(ValueError, match='unrecognized region labels'):
        regional.validate_region_labels('ABC_fixture', ['Side Centre'])


@pytest.mark.parametrize('label', ['Centre', 'Middle Centre'])
def test_aggregate_csv_loader_normalizes_centre_spelling(tmp_path, monkeypatch, label):
    monkeypatch.setattr(regional, 'cross_camera_regional_comparison__BASE_DIR', tmp_path)
    folder = tmp_path / 'aggregate_input'
    folder.mkdir()
    path = folder / 'regional_time_series.csv'
    row = {column: '1' for column in regional.cross_camera_regional_comparison__REQUIRED_COLUMNS}
    row.update({'Region': label, 'Tracking Reliability': 'HIGH'})
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=regional.cross_camera_regional_comparison__REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerow(row)

    loaded = regional.cross_camera_regional_comparison__load_dataset('ABC_1', 'aggregate_input')

    assert loaded[0]['Region'] == 'Middle Centre'


@pytest.mark.parametrize('label', ['Centre', 'Middle Centre'])
def test_all_to_all_csv_loader_normalizes_centre_spelling(tmp_path, label):
    fields = ['Start Time Seconds', 'Region', 'Tracking Reliability'] + [
        item['column'] for item in regional.regional_cross_camera_comparison__METRICS.values()
    ]
    path = tmp_path / 'regional_time_series.csv'
    row = {'Start Time Seconds': '0', 'Region': label, 'Tracking Reliability': 'HIGH'}
    row.update({field: '1' for field in fields if field not in row})
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)

    loaded = regional.regional_cross_camera_comparison__load_camera_data('ABC_1', tmp_path)

    assert list(loaded) == ['Middle Centre']
