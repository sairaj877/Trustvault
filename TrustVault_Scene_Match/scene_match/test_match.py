"""Run: python test_match.py (synthetic cross-view activity checks)."""
import numpy as np

from match import DT, audio_offset, compare


def track(track_id, label, intervals, local_start, local_end, camera_b=False):
    local_times = np.arange(local_start, local_end + DT / 2, DT)
    global_times = local_times + (3.0 if camera_b else 0.0)
    positions = []
    point = np.zeros(2, dtype=float)
    for time in global_times:
        moving = any(start <= time < end for start, end in intervals)
        if moving:
            point = point + np.array([5.0, 3.0 * np.sin(time * 0.35 + track_id)])
        x, y = point
        if camera_b:
            x, y = 0.65 * x + 0.25 * y + 100, -0.15 * x + 0.75 * y + 60
            height = 72
        else:
            height = 120
        positions.append({
            "t": round(float(time - (3.0 if camera_b else 0.0)), 3),
            "x": float(x), "y": float(y),
            "box": [x - height * 0.25, y - height, x + height * 0.25, y],
        })
    return {"id": track_id, "label": label, "points": positions}


patterns = [
    [(2, 5), (8, 12), (15, 18)],
    [(1, 3), (6, 10), (13, 19)],
    [(4, 7), (11, 14), (17, 20)],
]
video_a = {"tracks": [
    track(index, "person", pattern, 0, 20)
    for index, pattern in enumerate(patterns, 1)
]}
video_b = {"tracks": [
    track(index, "person", pattern, 0, 17, camera_b=True)
    for index, pattern in enumerate(patterns, 1)
]}
same = compare(video_a, video_b)
print("same activity :", same["verdict"], same["score"], same["offset"])
assert same["verdict"] == "SAME SCENE"
assert abs(same["offset"] + 3.0) <= 0.4
assert len(same["pairs"]) == 3

different = compare(
    video_a,
    {"tracks": [
        track(index, "car", [(1, 2), (5, 6), (9, 10)], 0, 20)
        for index in range(1, 4)
    ]},
)
print("different classes:", different["verdict"], different["score"])
assert different["verdict"] == "DIFFERENT SCENE"

empty = compare({"tracks": []}, {"tracks": []})
assert empty["verdict"] == "INCONCLUSIVE"
assert empty["parts"]["Movement pattern"] is None

still = {
    "media_type": "image",
    "perceptual_hash": "0000000000000000",
    "tracks": [{
        "id": 1, "label": "person",
        "points": [{"t": 0, "x": 20, "y": 30, "box": [10, 5, 30, 30]}],
    }],
}
moving_clip = {
    "media_type": "video",
    "frame_hashes": ["ffffffffffffffff", "00000000000000ff"],
    "tracks": [track(1, "person", [(1, 4)], 0, 5)],
}
image_video = compare(still, moving_clip)
assert image_video["verdict"] == "VISUAL SIMILARITY"
assert image_video["parts"]["Object correspondence"] == 100
assert image_video["parts"]["Scene semantics"] == 100
assert image_video["media_types"] == {"a": "image", "b": "video"}
assert image_video["visual_similarity"] == 88

similar_image = {
    **still,
    "perceptual_hash": "0000000000000fff",
}
near_duplicate_images = compare(still, similar_image)
assert near_duplicate_images["verdict"] == "VISUAL SIMILARITY"
assert near_duplicate_images["score"] == 87

same_image = {
    **still,
}
duplicate_images = compare(still, same_image)
assert duplicate_images["verdict"] == "HIGH VISUAL SIMILARITY"
assert duplicate_images["score"] == 100
assert duplicate_images["visual_similarity"] == 100

audio_a = np.random.default_rng(4).normal(size=180)
audio_b = np.r_[np.zeros(13), audio_a[:-13]]
audio_sync = audio_offset(audio_a, audio_b)
assert audio_sync is not None and abs(audio_sync[0] - 1.3) < 0.01
print("PASSED")
