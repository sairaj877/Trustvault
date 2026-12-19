import io
import shutil
import subprocess
import time

import cv2
import numpy as np
import pytest
from PIL import Image

import app
import core


def create_clip(path, frame_size=(320, 240), codec="mp4v"):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*codec), 10, frame_size
    )
    if not writer.isOpened():
        pytest.skip("OpenCV could not create the synthetic test video.")
    rng = np.random.default_rng(1)
    for index in range(30):
        frame = np.full((frame_size[1], frame_size[0], 3), 25, np.uint8)
        left = min(20 + index * 3, frame_size[0] - 61)
        cv2.rectangle(frame, (left, 70), (left + 60, 160), (80, 80, 80), -1)
        noise = rng.normal(0, 7, frame.shape)
        writer.write(np.clip(frame + noise, 0, 255).astype(np.uint8))
    writer.release()


@pytest.fixture
def isolated_data(tmp_path, monkeypatch):
    root = tmp_path / "trustvault-data"
    monkeypatch.setattr(app, "DATA_ROOT", root)
    with app.JOBS_LOCK:
        app.JOBS.clear()
    return root


def upload(client, path, filename=None):
    with open(path, "rb") as source:
        return client.post(
            "/upload",
            data={"video": (io.BytesIO(source.read()), filename or path.name)},
            content_type="multipart/form-data",
        )


def wait_for_status(client, job_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get("/status/" + job_id)
        assert response.status_code == 200
        state = response.get_json()
        if state["status"] != "running":
            return state
        time.sleep(0.1)
    pytest.fail("Enhancement did not finish before the test timeout.")


def test_full_flow_preserves_original_and_serves_validated_derivative(
    tmp_path, isolated_data
):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required for the video pipeline test.")
    source = tmp_path / "dark.mp4"
    create_clip(source)
    client = app.app.test_client()

    uploaded = upload(client, source)
    assert uploaded.status_code == 200
    analysis = uploaded.get_json()
    assert "Low average brightness" in analysis["issues"]
    job_id = analysis["id"]
    original_path = isolated_data / "uploads" / "originals" / (job_id + "_original.mp4")
    original_hash = core.sha256(str(original_path))

    started = client.post(
        "/enhance/" + job_id,
        json={
            "ops": ["gamma", "denoise"],
            "parameters": {"gamma": {"gamma": 1.8}},
            "user": "test investigator",
        },
    )
    assert started.status_code == 202
    result = wait_for_status(client, job_id)
    assert result["status"] == "done", result.get("error")
    manifest = result["manifest"]
    assert result["chain_ok"]
    assert manifest["original_sha256"] == analysis["sha256"] == core.sha256(str(original_path))
    assert manifest["frames_processed"] == 30
    assert manifest["output"]["frames"] == 30
    assert manifest["software"]["codec"] == "h264"
    assert manifest["preservation_verified"] is True
    assert [operation["name"] for operation in manifest["operations"]] == ["denoise", "gamma"]
    assert original_path.is_file()
    assert core.sha256(str(original_path)) == original_hash

    derivative = isolated_data / "outputs" / "enhanced" / (job_id + "_enhanced.mp4")
    assert derivative.is_file() and derivative.stat().st_size > 0
    assert derivative.parent != original_path.parent
    capture = cv2.VideoCapture(str(derivative))
    assert capture.isOpened()
    ok, frame = capture.read()
    capture.release()
    assert ok and frame is not None

    ranged = client.get(result["files"]["enhanced"], headers={"Range": "bytes=0-31"})
    assert ranged.status_code == 206
    assert ranged.mimetype == "video/mp4"
    assert len(ranged.data) == 32
    assert client.get(result["files"]["original"], headers={"Range": "bytes=0-15"}).status_code == 206
    assert client.get(result["files"]["manifest"]).mimetype == "application/json"
    report = client.get(result["files"]["report"])
    assert report.status_code == 200 and report.mimetype == "application/pdf"
    assert report.data.startswith(b"%PDF")
    assert client.get("/api/history").get_json()[0]["job_id"] == job_id
    assert core.verify_chain(str(isolated_data))


def test_upload_rejects_bad_video_and_unsupported_extension(isolated_data):
    client = app.app.test_client()
    bad = client.post(
        "/upload",
        data={"video": (io.BytesIO(b"not a video"), "broken.mp4")},
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400
    assert "error" in bad.get_json()

    unsupported = client.post(
        "/upload",
        data={"video": (io.BytesIO(b"data"), "image.txt")},
        content_type="multipart/form-data",
    )
    assert unsupported.status_code == 400


def test_mp4_avi_mov_and_mkv_containers_can_be_analyzed(
    tmp_path, isolated_data
):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required to create synthetic container variants.")
    source = tmp_path / "source.mp4"
    create_clip(source)
    variants = [
        ("avi", ["-c:v", "mjpeg", "-q:v", "4"]),
        ("mov", ["-c:v", "libx264", "-movflags", "+faststart"]),
        ("mkv", ["-c:v", "ffv1"]),
    ]
    client = app.app.test_client()
    for extension, codec_args in variants:
        converted = tmp_path / ("converted." + extension)
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
             "-an", *codec_args, str(converted)],
            check=True,
            capture_output=True,
        )
        response = upload(client, converted)
        assert response.status_code == 200, response.get_json()
        assert response.get_json()["meta"]["frames"] == 30


def test_video_upload_accepts_decoder_supported_container_with_unlisted_extension(
    tmp_path, isolated_data
):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required to create a WebM test video.")
    source = tmp_path / "source.mp4"
    create_clip(source)
    webm = tmp_path / "source.webm"
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-an", "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8",
         str(webm)],
        check=True,
        capture_output=True,
    )
    response = upload(app.app.test_client(), webm)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["meta"]["frames"] == 30


def test_image_enhancement_preserves_original_and_returns_png_derivative(isolated_data):
    source = io.BytesIO()
    image = Image.new("RGBA", (16, 12), (32, 48, 64, 127))
    image.save(source, format="WEBP")
    response = app.app.test_client().post(
        "/image/enhance",
        data={
            "image": (io.BytesIO(source.getvalue()), "sample.photo"),
            "ops": ["gamma"],
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200, response.get_json()
    result = response.get_json()
    assert result["width"] == 16 and result["height"] == 12
    assert result["original_sha256"] != result["enhanced_sha256"]
    original = app.app.test_client().get(result["original"])
    derivative = app.app.test_client().get(result["enhanced"])
    assert original.status_code == 200
    assert derivative.status_code == 200 and derivative.mimetype == "image/png"
    with Image.open(io.BytesIO(derivative.data)) as output:
        assert output.size == (16, 12)
        assert output.getpixel((0, 0))[3] == 127


def test_invalid_operations_are_rejected_before_start(isolated_data, tmp_path):
    source = tmp_path / "dark.mp4"
    create_clip(source)
    client = app.app.test_client()
    analysis = upload(client, source).get_json()

    unknown = client.post(
        "/enhance/" + analysis["id"], json={"ops": ["invented-filter"]}
    )
    assert unknown.status_code == 400
    outside_range = client.post(
        "/enhance/" + analysis["id"],
        json={"ops": ["gamma"], "parameters": {"gamma": {"gamma": 9}}},
    )
    assert outside_range.status_code == 400
    assert client.get("/status/" + analysis["id"]).get_json()["status"] == "ready"


def test_audit_chain_detects_record_mutation(tmp_path):
    root = str(tmp_path / "audit")
    core.audit(root, {"case": "one"})
    assert core.verify_chain(root)
    connection = core.db(root)
    try:
        connection.execute("DROP TRIGGER no_update")
        connection.execute("UPDATE log SET record = ? WHERE seq = 1", ('{"case":"changed"}',))
        connection.commit()
    finally:
        connection.close()
    assert not core.verify_chain(root)
