from video_analysis import regional_cross_camera_analysis as regional


def test_pair_selector_defaults_to_abc_and_supports_xyz():
    assert regional.select_camera_pair("") == ("ABC_1", "ABC_2")
    assert regional.select_camera_pair("1") == ("ABC_1", "ABC_2")
    assert regional.select_camera_pair("2") == ("XYZ_1", "XYZ_2")
    assert regional.select_camera_pair(("XYZ_2", "XYZ_1")) == ("XYZ_1", "XYZ_2")


def test_aggregate_entry_point_loads_only_selected_abc_data(monkeypatch, tmp_path):
    loaded = []

    monkeypatch.setattr(
        regional, "cross_camera_regional_comparison__load_dataset",
        lambda camera, folder: loaded.append(camera) or [],
    )
    monkeypatch.setattr(regional, "cross_camera_regional_comparison__aggregate_dataset", lambda *_: [])
    monkeypatch.setattr(regional, "create_pair_run_dir", lambda *_args: tmp_path)
    monkeypatch.setattr(regional, "cross_camera_regional_comparison__save_time_series", lambda *_: None)
    monkeypatch.setattr(regional, "cross_camera_regional_comparison__save_offset_results", lambda *_: None)
    monkeypatch.setattr(regional, "cross_camera_regional_comparison__create_pair_chart", lambda *_: None)
    monkeypatch.setattr(regional, "cross_camera_regional_comparison__create_offset_chart", lambda *_: None)
    monkeypatch.setattr(regional, "cross_camera_regional_comparison__write_summary", lambda *_: None)

    regional.cross_camera_regional_comparison__main(camera_pair="ABC")

    assert loaded == ["ABC_1", "ABC_2"]


def test_all_to_all_entry_point_loads_only_selected_abc_data(monkeypatch, tmp_path):
    loaded = []

    monkeypatch.setattr(
        regional, "regional_cross_camera_comparison__load_camera_data",
        lambda camera, folder: loaded.append(camera) or {},
    )
    monkeypatch.setattr(regional, "create_pair_run_dir", lambda *_args: tmp_path)
    monkeypatch.setattr(regional, "regional_cross_camera_comparison__run_camera_pair", lambda *_: [])
    monkeypatch.setattr(regional, "regional_cross_camera_comparison__write_summary_report", lambda *_: None)

    regional.regional_cross_camera_comparison__main(camera_pair="ABC")

    assert loaded == ["ABC_1", "ABC_2"]


def test_pair_selector_rejects_unrecognized_and_cross_pair_inputs():
    for choice in ("both", "camera1", ("ABC_1", "XYZ_2")):
        try:
            regional.select_camera_pair(choice)
        except ValueError:
            continue
        raise AssertionError(f"Expected rejection for {choice!r}")
