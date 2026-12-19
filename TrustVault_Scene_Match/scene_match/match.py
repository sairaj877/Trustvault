"""Compare object activity and event timing without assuming shared image coordinates."""
import subprocess
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

DT = 0.2
MIN_OVERLAP = 1.2
MOVE_THRESHOLD = 0.18
MATCH_THRESHOLD = 0.52
MOTION_LAG = 3
WEIGHTS = {
    "Object correspondence": 0.25,
    "Movement pattern": 0.30,
    "Action/event sequence": 0.20,
    "Temporal alignment": 0.15,
    "Scene semantics": 0.10,
}


def resample(data):
    """Create body-size-normalized movement profiles on a common time grid."""
    out = []
    for track in data.get("tracks", []):
        points = track.get("points", [])
        if len(points) < 2:
            continue
        points = sorted(points, key=lambda point: point["t"])
        times = np.asarray([point["t"] for point in points], dtype=float)
        unique = np.r_[True, np.diff(times) > 0]
        times = times[unique]
        points = [point for point, keep in zip(points, unique) if keep]
        if len(times) < 2:
            continue

        first = int(np.ceil(times[0] / DT - 1e-9))
        last = int(np.floor(times[-1] / DT + 1e-9))
        grid = np.arange(first, last + 1)
        if len(grid) < 2:
            continue
        sample_times = grid * DT
        xy = np.column_stack([
            np.interp(sample_times, times, [point[axis] for point in points])
            for axis in ("x", "y")
        ])
        heights = np.asarray([
            max(point["box"][3] - point["box"][1], 1) for point in points
        ])
        heights = np.interp(sample_times, times, heights)

        # A short displacement divided by object height is more robust to scale
        # changes than raw pixels, while never comparing coordinates across views.
        speed = np.zeros(len(grid), dtype=float)
        for index in range(MOTION_LAG, len(grid)):
            distance = np.linalg.norm(xy[index] - xy[index - MOTION_LAG])
            scale = max(float(np.mean(heights[index - MOTION_LAG:index + 1])), 1.0)
            speed[index] = distance / scale / (MOTION_LAG * DT)

        out.append({
            "id": track.get("id"),
            "label": track.get("label", "unknown"),
            "hist": track.get("hist"),
            "speed": dict(zip(grid.tolist(), speed.tolist())),
        })
    return out


def _family(label):
    if label in {"person"}:
        return "person"
    if label in {"bicycle", "motorcycle", "car", "bus", "truck", "train"}:
        return "vehicle"
    if label in {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
                 "zebra", "giraffe"}:
        return "animal"
    return label


def _aligned_speeds(a, b, offset):
    times = sorted(time for time in a["speed"] if time + offset in b["speed"])
    if len(times) * DT < MIN_OVERLAP:
        return None
    return (np.asarray([a["speed"][time] for time in times]),
            np.asarray([b["speed"][time + offset] for time in times]))


def _movement_similarity(speeds):
    if speeds is None:
        return None
    speed_a, speed_b = speeds
    active_a = speed_a >= MOVE_THRESHOLD
    active_b = speed_b >= MOVE_THRESHOLD
    if not active_a.any() and not active_b.any():
        return 0.35
    if not active_a.any() or not active_b.any():
        return 0.0

    intersection = int(np.logical_and(active_a, active_b).sum())
    f1 = 2 * intersection / (int(active_a.sum()) + int(active_b.sum()))
    agreement = float(np.mean(active_a == active_b))
    median_a = max(float(np.median(speed_a[active_a])), MOVE_THRESHOLD)
    median_b = max(float(np.median(speed_b[active_b])), MOVE_THRESHOLD)
    profile_a = np.log1p(speed_a / median_a)
    profile_b = np.log1p(speed_b / median_b)
    profile = float(np.exp(-np.mean(np.abs(profile_a - profile_b))))
    return float(np.clip(0.65 * f1 + 0.20 * agreement + 0.15 * profile, 0, 1))


def _pair_score(a, b, offset):
    if _family(a["label"]) != _family(b["label"]):
        return None
    speeds = _aligned_speeds(a, b, offset)
    movement = _movement_similarity(speeds)
    if movement is None:
        return None
    category = 1.0 if a["label"] == b["label"] else 0.75
    score = 0.94 * movement + 0.06 * category
    return score, movement, speeds


def _assign(a_tracks, b_tracks, offset):
    if not a_tracks or not b_tracks:
        return []
    scores = np.full((len(a_tracks), len(b_tracks)), -1.0)
    details = {}
    for i, a in enumerate(a_tracks):
        for j, b in enumerate(b_tracks):
            pair = _pair_score(a, b, offset)
            if pair is not None:
                scores[i, j] = pair[0]
                details[(i, j)] = pair
    rows, cols = linear_sum_assignment(-scores)
    return [
        {"i": i, "j": j, "score": float(scores[i, j]),
         "movement": float(details[(i, j)][1]),
         "overlap": len(details[(i, j)][2][0]) * DT,
         "activity_a": float(np.mean(details[(i, j)][2][0] >= MOVE_THRESHOLD)),
         "activity_b": float(np.mean(details[(i, j)][2][1] >= MOVE_THRESHOLD))}
        for i, j in zip(rows, cols)
        if scores[i, j] >= MATCH_THRESHOLD
    ]


def envelope(path):
    """Return a normalized 100 ms audio-energy sequence, if audio is available."""
    if path is None:
        return None
    try:
        import imageio_ffmpeg
        result = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
             "-t", "30", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
            capture_output=True, timeout=60, check=False,
        )
    except (ImportError, OSError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    raw = result.stdout
    audio = np.abs(np.frombuffer(raw[:len(raw) // 2 * 2], np.int16).astype(float))
    if len(audio) < 8000:
        return None
    blocks = audio[:len(audio) // 800 * 800].reshape(-1, 800).mean(axis=1)
    deviation = float(blocks.std())
    if deviation <= 1:
        return None
    return (blocks - blocks.mean()) / deviation


def audio_offset(audio_a, audio_b):
    """Return (seconds, correlation) for the offset mapping A time to B time."""
    if audio_a is None or audio_b is None:
        return None
    best = (None, -1.0)
    for lag in range(-min(len(audio_a), 300), min(len(audio_b), 300) + 1):
        if lag >= 0:
            count = min(len(audio_a), len(audio_b) - lag)
            first, second = audio_a[:count], audio_b[lag:lag + count]
        else:
            count = min(len(audio_a) + lag, len(audio_b))
            first, second = audio_a[-lag:-lag + count], audio_b[:count]
        if count < 10:
            continue
        first = first - first.mean()
        second = second - second.mean()
        denominator = np.linalg.norm(first) * np.linalg.norm(second)
        correlation = float(np.dot(first, second) / denominator) if denominator else -1.0
        if correlation > best[1]:
            best = (lag / 10, correlation)
    return best if best[1] >= 0.35 else None


def _activity_events(track):
    times = sorted(track["speed"])
    if not times:
        return []
    states = np.asarray([track["speed"][time] >= MOVE_THRESHOLD for time in times], dtype=int)
    if len(states) >= 3:
        smoothed = np.convolve(states, np.ones(3, dtype=int), mode="same")
        states = (smoothed >= 2).astype(int)
    out = []
    for index in range(1, len(states)):
        if states[index] != states[index - 1]:
            time = times[index] * DT
            if states[index] and time <= times[0] * DT + (MOTION_LAG + 1) * DT:
                continue
            out.append({
                "type": "starts_moving" if states[index] else "stops",
                "time": round(time, 1),
            })
    return out


def _compare_events(a_tracks, b_tracks, pairs, offset):
    events_a, events_b, report = [], [], []
    corresponding_ids = {}
    for pair in pairs:
        track_a, track_b = a_tracks[pair["i"]], b_tracks[pair["j"]]
        corresponding_ids[f"A{track_a['id']}"] = f"B{track_b['id']}"
        for event in _activity_events(track_a):
            events_a.append({**event, "object": f"A{track_a['id']}", "label": track_a["label"]})
        for event in _activity_events(track_b):
            events_b.append({**event, "object": f"B{track_b['id']}", "label": track_b["label"]})

    available = set()
    hits = 0
    for event_a in events_a:
        candidates = [
            (abs(event_a["time"] + offset * DT - event_b["time"]), index, event_b)
            for index, event_b in enumerate(events_b)
            if (
                index not in available
                and event_a["type"] == event_b["type"]
                and event_b["object"] == corresponding_ids[event_a["object"]]
            )
        ]
        if candidates:
            delta, index, event_b = min(candidates, key=lambda item: item[0])
            if delta <= 1.2:
                available.add(index)
                hits += 1
                report.append({
                    "type": event_a["type"], "a": event_a["object"], "b": event_b["object"],
                    "time_a": event_a["time"], "time_b": event_b["time"],
                    "status": "matched",
                })
                continue
        report.append({
            "type": event_a["type"], "a": event_a["object"], "b": None,
            "time_a": event_a["time"], "time_b": None, "status": "A only",
        })
    for index, event_b in enumerate(events_b):
        if index not in available:
            report.append({
                "type": event_b["type"], "a": None, "b": event_b["object"],
                "time_a": None, "time_b": event_b["time"], "status": "B only",
            })
    total = len(events_a) + len(events_b)
    score = (2 * hits / total) if total else None
    return score, report


def _scene_semantics(a_tracks, b_tracks):
    labels_a = {track["label"] for track in a_tracks}
    labels_b = {track["label"] for track in b_tracks}
    union = labels_a | labels_b
    similarity = len(labels_a & labels_b) / len(union) if union else None
    return similarity, {
        "common_categories": sorted(labels_a & labels_b),
        "only_in_a": sorted(labels_a - labels_b),
        "only_in_b": sorted(labels_b - labels_a),
        "note": "Object categories are weak scene context, not proof of a shared location.",
    }


def _object_category_similarity(data_a, data_b):
    labels_a = [track["label"] for track in data_a.get("tracks", [])]
    labels_b = [track["label"] for track in data_b.get("tracks", [])]
    if not labels_a or not labels_b:
        return None
    counts_a, counts_b = Counter(labels_a), Counter(labels_b)
    common = sum((counts_a & counts_b).values())
    return 2 * common / (len(labels_a) + len(labels_b))


def _visual_similarity(data_a, data_b):
    def hashes(data):
        if data.get("media_type") == "image":
            image_hash = data.get("perceptual_hash")
            return [image_hash] if image_hash else []
        return data.get("frame_hashes", [])

    hashes_a, hashes_b = hashes(data_a), hashes(data_b)
    similarities = []
    for hash_a in hashes_a:
        for hash_b in hashes_b:
            try:
                distance = (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()
            except (TypeError, ValueError):
                continue
            similarities.append(1 - distance / 64)
    return max(similarities) if similarities else None


def _search(a_tracks, b_tracks, audio_hint):
    all_a = [time for track in a_tracks for time in track["speed"]]
    all_b = [time for track in b_tracks for time in track["speed"]]
    if not all_a or not all_b:
        return 0, [], 0.0, audio_hint
    min_a, max_a = min(all_a), max(all_a)
    min_b, max_b = min(all_b), max(all_b)
    candidates = []
    for offset in range(min_b - max_a, max_b - min_a + 1):
        pairs = _assign(a_tracks, b_tracks, offset)
        matched = len(pairs)
        coverage = 2 * matched / (len(a_tracks) + len(b_tracks)) if a_tracks and b_tracks else 0
        quality = coverage * (float(np.mean([pair["score"] for pair in pairs])) if pairs else 0)
        adjusted = quality
        if audio_hint is not None:
            seconds, correlation = audio_hint
            adjusted += 0.08 * correlation * np.exp(-abs(offset * DT - seconds) / 1.0)
        candidates.append((adjusted, quality, offset, pairs))
    if not candidates:
        return 0, [], 0.0, audio_hint
    best = max(candidates, key=lambda candidate: candidate[0])
    alternatives = [
        quality for _, quality, offset, _ in candidates
        if abs(offset - best[2]) * DT >= 1.0
    ]
    prominence = float(np.clip((best[1] - max(alternatives, default=0.0)) / 0.20, 0, 1))
    return best[2], best[3], prominence, audio_hint


def compare(data_a, data_b, video_a=None, video_b=None):
    tracks_a, tracks_b = resample(data_a), resample(data_b)
    media_type_a = data_a.get("media_type", "video")
    media_type_b = data_b.get("media_type", "video")
    has_image = media_type_a == "image" or media_type_b == "image"
    visual_score = _visual_similarity(data_a, data_b) if has_image else None
    audio_hint = (
        audio_offset(envelope(video_a), envelope(video_b))
        if video_a and video_b and not has_image else None
    )
    offset, selected, prominence, audio_hint = _search(tracks_a, tracks_b, audio_hint)
    pairs = []
    for pair in selected:
        track_a, track_b = tracks_a[pair["i"]], tracks_b[pair["j"]]
        pairs.append({
            "a": track_a["id"], "b": track_b["id"], "label": track_a["label"],
            "label_a": track_a["label"], "label_b": track_b["label"],
            "score": round(pair["score"], 3),
            "movement_similarity": round(pair["movement"], 3),
            "overlap_seconds": round(pair["overlap"], 1),
            "activity_a_percent": round(100 * pair["activity_a"]),
            "activity_b_percent": round(100 * pair["activity_b"]),
        })

    action_score, event_report = _compare_events(tracks_a, tracks_b, selected, offset)
    scene_score, environment = _scene_semantics(
        [{"label": track["label"]} for track in data_a.get("tracks", [])],
        [{"label": track["label"]} for track in data_b.get("tracks", [])],
    )
    object_score = None
    movement_score = None
    if tracks_a and tracks_b:
        coverage = 2 * len(selected) / (len(tracks_a) + len(tracks_b))
        object_score = coverage * (
            float(np.mean([pair["score"] for pair in selected])) if selected else 0.0
        )
    elif has_image:
        object_score = _object_category_similarity(data_a, data_b)
    if selected:
        movement_score = float(np.mean([pair["movement"] for pair in selected]))

    sync = "activity"
    audio_confidence = 0.0
    timing_score = prominence if prominence > 0 else None
    if audio_hint is not None:
        audio_seconds, audio_confidence = audio_hint
        if abs(offset * DT - audio_seconds) <= 1.0:
            sync = "audio"
            timing_score = max(audio_confidence, prominence)
        else:
            sync = "activity (audio disagrees)"
            timing_score = prominence if prominence > 0 else None
    elif prominence <= 0.05:
        sync = "ambiguous"

    features = {
        "Object correspondence": object_score,
        "Movement pattern": movement_score,
        "Action/event sequence": action_score,
        "Temporal alignment": timing_score,
        "Scene semantics": scene_score,
    }
    feature_weights = WEIGHTS
    if has_image:
        feature_weights = dict(WEIGHTS)
        if visual_score is not None:
            features["Visual image similarity"] = visual_score
            feature_weights["Visual image similarity"] = 0.75
    available = {name: value for name, value in features.items() if value is not None}
    score = (
        sum(feature_weights[name] * value for name, value in available.items())
        / sum(feature_weights[name] for name in available)
        if available else 0.0
    )
    evidence_coverage = (
        sum(feature_weights[name] for name in available) / sum(feature_weights.values())
    )
    support = 0.55 + 0.45 * min(1.0, min(len(tracks_a), len(tracks_b)) / 3)
    if audio_hint is not None:
        support = max(support, 0.55 + 0.45 * audio_confidence)
    confidence = float(np.clip(evidence_coverage * support, 0, 1))

    action_or_sync = (
        (action_score is not None and action_score >= 0.45)
        or (timing_score is not None and timing_score >= 0.55)
    )
    if has_image and visual_score is not None and visual_score >= 0.95:
        verdict = "HIGH VISUAL SIMILARITY"
        reason = (
            "The image and/or video frames have very similar perceptual hashes. "
            "Visual similarity does not prove the same physical scene."
        )
    elif has_image and visual_score is not None:
        verdict = "VISUAL SIMILARITY"
        reason = (
            "Perceptual hashes show similar image content. "
            "This score is not a probability or confirmation of the same scene."
        )
    elif has_image and scene_score is not None and scene_score >= 0.35:
        verdict = "CONTENT OVERLAP"
        reason = (
            "The media contain overlapping detected object categories. "
            "Category overlap alone cannot confirm the same scene."
        )
    elif has_image:
        verdict = "INCONCLUSIVE"
        reason = (
            "The detected object categories do not provide enough evidence "
            "to compare this image/video pair reliably."
        )
    elif (
        object_score is not None and object_score >= 0.35
        and movement_score is not None and movement_score >= 0.60
        and action_or_sync and score >= 0.58 and confidence >= 0.35
    ):
        verdict = "SAME SCENE"
        reason = "Matching object activity is supported by movement and event or timing evidence."
    elif (
        len(tracks_a) >= 3 and len(tracks_b) >= 3
        and scene_score is not None and scene_score <= 0.15
        and object_score is not None and object_score <= 0.15
        and confidence >= 0.35
    ):
        verdict = "DIFFERENT SCENE"
        reason = "Detected object categories and cross-view activity provide little common evidence."
    else:
        verdict = "INCONCLUSIVE"
        reason = "Available detections do not provide enough independent evidence for a reliable decision."

    explanations = [
        "Movement is compared as body-size-normalized moving/stationary activity profiles; screen coordinates and direction are not matched across cameras.",
        "Clothing colour and background keypoints are excluded from the score because they are unreliable across different viewpoints.",
        "Scene semantics use detected object categories only; this project does not yet detect or match environmental landmarks.",
    ]
    if not selected:
        explanations.append("No cross-view object activity pair passed the category, overlap, and movement checks.")
    if has_image:
        explanations.append(
            "Image/video comparisons use perceptual hashes of the still image and sampled video frames, "
            "detected object-category counts, and category overlap. Motion, actions, and timing "
            "cannot be measured from a still image."
        )
    if audio_hint is None:
        explanations.append("No reliable shared audio-energy pattern was found; temporal alignment relies on activity profiles.")
    elif abs(offset * DT - audio_hint[0]) > 1.0:
        explanations.append("The activity-derived offset disagrees with the audio-derived offset, so synchronization is uncertain.")

    return {
        "schema_version": 2,
        "media_types": {"a": media_type_a, "b": media_type_b},
        "visual_similarity": None if visual_score is None else round(100 * visual_score),
        "verdict": verdict,
        "reason": reason,
        "score": round(100 * score),
        "confidence": round(100 * confidence),
        "parts": {
            name: None if value is None else round(100 * value)
            for name, value in features.items()
        },
        "offset": round(offset * DT, 1),
        "sync": sync,
        "alignment": {
            "offset_seconds": round(offset * DT, 1),
            "method": sync,
            "confidence": round(100 * (audio_confidence if sync == "audio" else prominence)),
            "audio_offset_seconds": None if audio_hint is None else round(audio_hint[0], 1),
        },
        "pairs": pairs,
        "events": event_report,
        "environment": environment,
        "explanations": explanations,
    }
