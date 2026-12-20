from unittest.mock import mock_open
from types import SimpleNamespace

import cv2
import numpy as np

from video_analysis import frame_comparison, metadata_analyzer, motion_analysis
from video_analysis import video_processor
from video_analysis.feature_matching import (
    _estimate_homography,
    _ratio_test_matches,
)
from video_analysis.timestamp_sources import describe_timestamp
from video_analysis import timestamp_alignment


class FakeCapture:
    def __init__(self, *, opened=True, fps=2.0, frame_count=5):
        self.opened = opened
        self.fps = fps
        self.frame_count = frame_count
        self.frame_index = 0
        self.release_calls = 0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
            cv2.CAP_PROP_FRAME_WIDTH: 8,
            cv2.CAP_PROP_FRAME_HEIGHT: 6,
            cv2.CAP_PROP_FOURCC: int.from_bytes(b"avc1", "little"),
        }.get(prop, 0)

    def read(self):
        if self.frame_index >= self.frame_count:
            return False, None
        self.frame_index += 1
        return True, np.zeros((6, 8, 3), dtype=np.uint8)

    def release(self):
        self.release_calls += 1


def test_ratio_filter_keeps_each_algorithms_threshold():
    first = SimpleNamespace(distance=5, queryIdx=0, trainIdx=0)
    borderline = SimpleNamespace(distance=7.2, queryIdx=1, trainIdx=1)
    second = SimpleNamespace(distance=10, queryIdx=0, trainIdx=0)
    second_borderline = SimpleNamespace(distance=10, queryIdx=1, trainIdx=1)

    pairs = [(first, second), (borderline, second_borderline), (first,)]

    assert _ratio_test_matches(pairs, 0.7) == [first]
    assert _ratio_test_matches(pairs, 0.75) == [first, borderline]


def test_homography_estimation_preserves_translation():
    points = [(0, 0), (100, 0), (100, 100), (0, 100), (50, 50)]
    keypoints1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in points]
    keypoints2 = [cv2.KeyPoint(float(x + 7), float(y - 3), 1) for x, y in points]
    matches = [SimpleNamespace(queryIdx=i, trainIdx=i) for i in range(len(points))]

    matrix, mask = _estimate_homography(keypoints1, keypoints2, matches)

    assert matrix is not None
    assert mask is not None
    assert int(mask.sum()) == len(points)
    assert abs(matrix[0, 2] - 7) < 1e-3
    assert abs(matrix[1, 2] + 3) < 1e-3
    assert _estimate_homography(keypoints1, keypoints2, matches[:3]) == (None, None)


def test_template_comparison_releases_captures_when_open_fails(monkeypatch):
    created = []

    def capture(_path):
        item = FakeCapture(opened=(not created))
        created.append(item)
        return item

    monkeypatch.setattr(cv2, "VideoCapture", capture)
    frame_comparison.frame_comparison__compare_videos("a.mp4", "b.mp4")

    assert [item.release_calls for item in created] == [1, 1]


def test_video_processor_preserves_metadata_and_sampling(monkeypatch):
    cap = FakeCapture()
    written_paths = []
    monkeypatch.setattr(video_processor.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: cap)
    monkeypatch.setattr(video_processor.os, "makedirs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        cv2,
        "imwrite",
        lambda path, _frame: written_paths.append(path) or True,
    )
    monkeypatch.setattr("builtins.open", mock_open())

    result = video_processor.process_video("fixture.mp4")

    assert result == {
        "filename": "fixture.mp4",
        "fps": 2.0,
        "frame_count": 5,
        "width": 8,
        "height": 6,
        "duration_seconds": 2.5,
    }
    assert written_paths == [
        "video_analysis/frames/frame_0.jpg",
        "video_analysis/frames/frame_1.jpg",
    ]
    assert cap.release_calls == 1


def test_video_processor_releases_capture_when_open_fails(monkeypatch):
    cap = FakeCapture(opened=False)
    monkeypatch.setattr(video_processor.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: cap)

    result = video_processor.process_video("fixture.mp4")

    assert result is None
    assert cap.release_calls == 1


def test_metadata_analyzer_releases_capture(monkeypatch):
    cap = FakeCapture()
    monkeypatch.setattr(metadata_analyzer.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(metadata_analyzer.os.path, "getsize", lambda _path: 1234)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: cap)

    result = metadata_analyzer.analyze_video_metadata("fixture.mp4")

    assert result["status"] == "SUCCESS"
    assert result["duration_seconds"] == 2.5
    assert result["codec"] == "avc1"
    assert cap.release_calls == 1


def test_timestamp_provenance_does_not_assume_utc_for_naive_value():
    result = describe_timestamp("2026-12-15T05:23:27", "embedded_metadata")

    assert result["parsed"] == "2026-12-15T05:23:27"
    assert result["timezone"] == "unspecified"
    assert result["utc"] is None
    assert result["reliability"] == "EMBEDDED_UNVERIFIED"


def test_timestamp_provenance_converts_explicit_timezone():
    result = describe_timestamp("2026-12-15T05:23:27+05:30", "embedded_metadata")

    assert result["utc"] == "2026-12-14T23:53:27+00:00"


def test_ffprobe_metadata_parses_fraction_and_creation_time():
    result = metadata_analyzer._extract_ffprobe({
        "format": {"format_name": "mov,mp4", "duration": "10.25", "tags": {
            "creation_time": "2026-12-15T05:23:27.000000Z"}},
        "streams": [{"codec_type": "video", "codec_name": "h264", "width": 640,
                     "height": 480, "avg_frame_rate": "30000/1001", "nb_frames": "307",
                     "time_base": "1/30000", "tags": {}}],
    })

    assert result["fps"] == 30000 / 1001
    assert result["duration_seconds"] == 10.25
    assert result["creation_time_candidates"][0]["timestamp"]["utc"] == "2026-12-15T05:23:27+00:00"
    assert result["creation_time_candidates"][0]["timestamp"]["reliability"] == "EMBEDDED_UNVERIFIED"


def test_alignment_refuses_known_cross_pair_comparison():
    try:
        timestamp_alignment.find_timestamp_alignment("ABC_1.mp4", "XYZ_2.mp4")
    except ValueError as error:
        assert "Refusing" in str(error)
    else:
        raise AssertionError("ABC and XYZ inputs must remain isolated")


def test_combined_alignment_does_not_promote_an_isolated_sift_match():
    sift = {"offset_seconds": 0, "longest_sequence": 1}
    motion = {"offset_seconds": 0, "longest_sequence": 8, "correlation": 0.95}

    assert timestamp_alignment.print_combined_interpretation(sift, motion) == "ISOLATED MATCH"


def test_camera_motion_estimator_keeps_translation_result():
    cv2.setRNGSeed(7)
    rng = np.random.default_rng(7)
    frame1 = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    frame2 = cv2.warpAffine(
        frame1,
        np.float32([[1, 0, 4], [0, 1, -3]]),
        (320, 240),
    )

    result = motion_analysis.camera_motion_compensation__estimate_camera_motion(
        frame1, frame2
    )

    assert result["status"] == "SUCCESS"
    assert abs(result["translation_x"] - 4) < 0.5
    assert abs(result["translation_y"] + 3) < 0.5
