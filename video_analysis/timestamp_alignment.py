
import os
import cv2
import math
import json
import csv
import numpy as np
from video_analysis.metadata_analyzer import analyze_video_metadata


# ==========================================
# ALIGNMENT SETTINGS
# ==========================================

DEFAULT_INTERVAL = 2
DEFAULT_MAX_OFFSET_SECONDS = 30

MINIMUM_INLIERS = 12
MINIMUM_INLIER_RATIO = 0.35
MINIMUM_CONSECUTIVE_PAIRS = 3

MINIMUM_MOTION_PAIRS = 6
MINIMUM_MOTION_CORRELATION = 0.60
MINIMUM_CORRELATION_MARGIN = 0.10

RATIO_THRESHOLD = 0.70
RANSAC_THRESHOLD = 5.0

MOTION_WIDTH = 320
MOTION_HEIGHT = 180


# ==========================================
# EXTRACT VIDEO FEATURES
# ==========================================

def extract_video_features(video_path, interval=DEFAULT_INTERVAL):

    if not os.path.exists(video_path):
        raise ValueError("Video file not found: " + video_path)

    if interval <= 0:
        raise ValueError("Sampling interval must be positive.")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise ValueError("Could not open video: " + video_path)

    extracted_frames = []

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS.")

        duration = total_frames / fps

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid video duration.")

        sift = cv2.SIFT_create(nfeatures=1500)

        timestamp = 0
        sample_slot = 0

        while timestamp < duration:

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                timestamp * 1000
            )

            success, frame = cap.read()

            if success and frame is not None:

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                keypoints, descriptors = sift.detectAndCompute(
                    gray,
                    None
                )

                small_gray = cv2.resize(
                    gray,
                    (MOTION_WIDTH, MOTION_HEIGHT)
                )

                extracted_frames.append({
                    "timestamp": timestamp,
                    "sample_slot": sample_slot,
                    "keypoints": keypoints,
                    "descriptors": descriptors,
                    "gray_small": small_gray
                })

            timestamp += interval
            sample_slot += 1

    finally:
        cap.release()

    return extracted_frames, duration


# ==========================================
# COMPARE ONE FRAME PAIR USING SIFT
# ==========================================

def compare_frames(frame1, frame2, matcher):

    descriptors1 = frame1["descriptors"]
    descriptors2 = frame2["descriptors"]

    if descriptors1 is None or descriptors2 is None:
        return None

    if len(descriptors1) < 2 or len(descriptors2) < 2:
        return None

    try:
        matches = matcher.knnMatch(
            descriptors1,
            descriptors2,
            k=2
        )

    except cv2.error:
        return None

    good_matches = []

    for pair in matches:

        if len(pair) == 2:

            first, second = pair

            if first.distance < RATIO_THRESHOLD * second.distance:
                good_matches.append(first)

    if len(good_matches) < 4:
        return None

    points1 = np.float32([
        frame1["keypoints"][match.queryIdx].pt
        for match in good_matches
    ]).reshape(-1, 1, 2)

    points2 = np.float32([
        frame2["keypoints"][match.trainIdx].pt
        for match in good_matches
    ]).reshape(-1, 1, 2)

    try:
        homography, mask = cv2.findHomography(
            points1,
            points2,
            cv2.RANSAC,
            RANSAC_THRESHOLD
        )

    except cv2.error:
        return None

    if homography is None or mask is None:
        return None

    if not np.all(np.isfinite(homography)):
        return None

    inliers = int(mask.ravel().sum())

    inlier_ratio = (
        inliers / len(good_matches)
        if good_matches else 0.0
    )

    return {
        "good_matches": len(good_matches),
        "inliers": inliers,
        "inlier_ratio": inlier_ratio
    }


# ==========================================
# FIND CONSECUTIVE SIFT MATCH SEQUENCES
# ==========================================

def find_consecutive_sequences(supporting_pairs):

    if not supporting_pairs:
        return []

    pairs = sorted(
        supporting_pairs,
        key=lambda item: item["slot1"]
    )

    sequences = []
    current_sequence = [pairs[0]]

    for pair in pairs[1:]:

        previous = current_sequence[-1]

        if (
            pair["slot1"] == previous["slot1"] + 1
            and pair["slot2"] == previous["slot2"] + 1
        ):
            current_sequence.append(pair)

        else:
            sequences.append(current_sequence)
            current_sequence = [pair]

    sequences.append(current_sequence)

    return sequences


# ==========================================
# EVALUATE ONE SIFT OFFSET
# ==========================================

def evaluate_sift_offset(
    frames1,
    frames2_by_slot,
    offset_steps,
    matcher,
    interval
):

    supporting_pairs = []
    total_compared = 0

    for frame1 in frames1:

        target_slot = frame1["sample_slot"] + offset_steps

        frame2 = frames2_by_slot.get(target_slot)

        if frame2 is None:
            continue

        total_compared += 1

        comparison = compare_frames(
            frame1,
            frame2,
            matcher
        )

        if comparison is None:
            continue

        if (
            comparison["inliers"] >= MINIMUM_INLIERS
            and comparison["inlier_ratio"] >= MINIMUM_INLIER_RATIO
        ):

            supporting_pairs.append({
                "slot1": frame1["sample_slot"],
                "slot2": frame2["sample_slot"],
                "timestamp1": frame1["timestamp"],
                "timestamp2": frame2["timestamp"],
                "good_matches": comparison["good_matches"],
                "inliers": comparison["inliers"],
                "inlier_ratio": comparison["inlier_ratio"]
            })

    sequences = find_consecutive_sequences(supporting_pairs)

    longest_sequence = max(
        sequences,
        key=len,
        default=[]
    )

    if longest_sequence:

        median_inliers = float(np.median([
            pair["inliers"]
            for pair in longest_sequence
        ]))

        median_ratio = float(np.median([
            pair["inlier_ratio"]
            for pair in longest_sequence
        ]))

    else:
        median_inliers = 0.0
        median_ratio = 0.0

    return {
        "offset_seconds": offset_steps * interval,
        "supporting_pairs": len(supporting_pairs),
        "longest_sequence": len(longest_sequence),
        "median_inliers": median_inliers,
        "median_inlier_ratio": median_ratio,
        "total_compared": total_compared,
        "sequence": longest_sequence
    }


# ==========================================
# EXTRACT MOTION FEATURES
# ==========================================

def extract_motion_features(frames):

    motion_records = []

    for index in range(1, len(frames)):

        previous = frames[index - 1]
        current = frames[index]

        # Missing samples must not be treated
        # as consecutive motion intervals.

        if (
            current["sample_slot"]
            != previous["sample_slot"] + 1
        ):
            continue

        previous_gray = previous["gray_small"]
        current_gray = current["gray_small"]

        try:
            flow = cv2.calcOpticalFlowFarneback(
                previous_gray,
                current_gray,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0
            )

        except cv2.error:
            continue

        if flow is None or not np.all(np.isfinite(flow)):
            continue

        magnitude, _ = cv2.cartToPolar(
            flow[..., 0],
            flow[..., 1]
        )

        if magnitude.size == 0:
            continue

        mean_magnitude = float(np.mean(magnitude))

        percentile_magnitude = float(
            np.percentile(magnitude, 90)
        )

        active_fraction = float(
            np.mean(magnitude > 0.5)
        )

        frame_difference = cv2.absdiff(
            previous_gray,
            current_gray
        )

        mean_difference = float(
            np.mean(frame_difference) / 255.0
        )

        if not all(np.isfinite(value) for value in [
            mean_magnitude,
            percentile_magnitude,
            active_fraction,
            mean_difference
        ]):
            continue

        motion_records.append({
            "slot": current["sample_slot"],
            "timestamp_start": previous["timestamp"],
            "timestamp_end": current["timestamp"],
            "mean_magnitude": mean_magnitude,
            "percentile_magnitude": percentile_magnitude,
            "active_fraction": active_fraction,
            "mean_difference": mean_difference
        })

    return motion_records


# ==========================================
# NORMALIZE MOTION ACTIVITY
# ==========================================

def normalize_motion_activity(records):

    if not records:
        return

    flow_values = np.array([
        item["mean_magnitude"]
        for item in records
    ], dtype=np.float64)

    difference_values = np.array([
        item["mean_difference"]
        for item in records
    ], dtype=np.float64)

    flow_std = float(np.std(flow_values))
    difference_std = float(np.std(difference_values))

    if flow_std > 1e-8:
        flow_z = (
            flow_values - np.mean(flow_values)
        ) / flow_std
    else:
        flow_z = np.zeros_like(flow_values)

    if difference_std > 1e-8:
        difference_z = (
            difference_values - np.mean(difference_values)
        ) / difference_std
    else:
        difference_z = np.zeros_like(difference_values)

    activity_scores = (flow_z + difference_z) / 2.0

    for index, record in enumerate(records):
        record["activity_score"] = float(
            activity_scores[index]
        )


# ==========================================
# FIND CONSECUTIVE MOTION SEQUENCES
# ==========================================

def find_consecutive_motion_sequences(pairs):

    if not pairs:
        return []

    pairs = sorted(
        pairs,
        key=lambda item: item["slot1"]
    )

    sequences = []
    current_sequence = [pairs[0]]

    for pair in pairs[1:]:

        previous = current_sequence[-1]

        if (
            pair["slot1"] == previous["slot1"] + 1
            and pair["slot2"] == previous["slot2"] + 1
        ):
            current_sequence.append(pair)

        else:
            sequences.append(current_sequence)
            current_sequence = [pair]

    sequences.append(current_sequence)

    return sequences


# ==========================================
# CALCULATE PEARSON CORRELATION
# ==========================================

def calculate_correlation(values1, values2):

    if len(values1) < 2 or len(values2) < 2:
        return 0.0

    array1 = np.asarray(values1, dtype=np.float64)
    array2 = np.asarray(values2, dtype=np.float64)

    if not np.all(np.isfinite(array1)):
        return 0.0

    if not np.all(np.isfinite(array2)):
        return 0.0

    if np.std(array1) < 1e-8:
        return 0.0

    if np.std(array2) < 1e-8:
        return 0.0

    correlation = float(np.corrcoef(array1, array2)[0, 1])

    if not np.isfinite(correlation):
        return 0.0

    return correlation


# ==========================================
# EVALUATE ONE MOTION OFFSET
# ==========================================

def evaluate_motion_offset(
    motion1,
    motion2_by_slot,
    offset_steps,
    interval
):

    supporting_pairs = []

    for item1 in motion1:

        target_slot = item1["slot"] + offset_steps

        item2 = motion2_by_slot.get(target_slot)

        if item2 is None:
            continue

        supporting_pairs.append({
            "slot1": item1["slot"],
            "slot2": item2["slot"],
            "timestamp1": item1["timestamp_end"],
            "timestamp2": item2["timestamp_end"],
            "score1": item1["activity_score"],
            "score2": item2["activity_score"]
        })

    sequences = find_consecutive_motion_sequences(
        supporting_pairs
    )

    longest_sequence = max(
        sequences,
        key=len,
        default=[]
    )

    if longest_sequence:

        scores1 = [
            pair["score1"]
            for pair in longest_sequence
        ]

        scores2 = [
            pair["score2"]
            for pair in longest_sequence
        ]

        correlation = calculate_correlation(
            scores1,
            scores2
        )

    else:
        correlation = 0.0

    return {
        "offset_seconds": offset_steps * interval,
        "supporting_pairs": len(supporting_pairs),
        "longest_sequence": len(longest_sequence),
        "correlation": correlation,
        "sequence": longest_sequence
    }


# ==========================================
# RUN SIFT ALIGNMENT
# ==========================================

def run_sift_alignment(
    frames1,
    frames2,
    interval,
    max_offset_seconds
):

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    frames2_by_slot = {
        frame["sample_slot"]: frame
        for frame in frames2
    }

    maximum_steps = math.floor(
        max_offset_seconds / interval
    )

    results = []

    for offset_steps in range(
        -maximum_steps,
        maximum_steps + 1
    ):

        result = evaluate_sift_offset(
            frames1,
            frames2_by_slot,
            offset_steps,
            matcher,
            interval
        )

        if result["longest_sequence"] > 0:
            results.append(result)

    results.sort(
        key=lambda item: (
            item["longest_sequence"],
            item["median_inliers"],
            item["median_inlier_ratio"]
        ),
        reverse=True
    )

    print("\n========== SIFT / RANSAC RESULTS ==========")

    if not results:
        print("No valid SIFT/RANSAC supporting matches.")
        print("SIFT RESULT: INSUFFICIENT")
        return None

    for result in results[:10]:

        print("\nOffset:", result["offset_seconds"], "seconds")

        print(
            "Supporting pairs:",
            result["supporting_pairs"]
        )

        print(
            "Longest consecutive sequence:",
            result["longest_sequence"]
        )

        print(
            "Median inliers:",
            round(result["median_inliers"], 2)
        )

        print(
            "Median inlier ratio:",
            round(result["median_inlier_ratio"], 3)
        )

    best = results[0]

    runner_up = next(
        (
            result for result in results[1:]
            if result["offset_seconds"] != best["offset_seconds"]
        ),
        None
    )

    print("\nSIFT BEST CANDIDATE")
    print("Offset:", best["offset_seconds"], "seconds")
    print("Longest sequence:", best["longest_sequence"])

    for pair in best["sequence"]:

        print(
            "Video 1:", pair["timestamp1"],
            "| Video 2:", pair["timestamp2"],
            "| Inliers:", pair["inliers"]
        )

    enough_support = (
        best["longest_sequence"] >= MINIMUM_CONSECUTIVE_PAIRS
    )

    clearly_better = (
        runner_up is None
        or best["longest_sequence"] > runner_up["longest_sequence"]
    )

    if enough_support and clearly_better:
        print("SIFT RESULT: STRONGER VISUAL CANDIDATE")

    elif enough_support:
        print("SIFT RESULT: AMBIGUOUS")

    else:
        print("SIFT RESULT: INSUFFICIENT")

    return best


# ==========================================
# RUN MOTION CORRELATION
# ==========================================

def run_motion_alignment(
    frames1,
    frames2,
    interval,
    max_offset_seconds
):

    motion1 = extract_motion_features(frames1)
    motion2 = extract_motion_features(frames2)

    normalize_motion_activity(motion1)
    normalize_motion_activity(motion2)

    print("\n========== MOTION CORRELATION RESULTS ==========")

    print("Video 1 motion intervals:", len(motion1))
    print("Video 2 motion intervals:", len(motion2))

    if not motion1 or not motion2:
        print("MOTION RESULT: INSUFFICIENT")
        print("Could not extract enough motion information.")
        return None

    motion2_by_slot = {
        item["slot"]: item
        for item in motion2
    }

    maximum_steps = math.floor(
        max_offset_seconds / interval
    )

    results = []

    for offset_steps in range(
        -maximum_steps,
        maximum_steps + 1
    ):

        result = evaluate_motion_offset(
            motion1,
            motion2_by_slot,
            offset_steps,
            interval
        )

        if result["longest_sequence"] > 0:
            results.append(result)

    eligible_results = [
        result for result in results
        if result["longest_sequence"] >= MINIMUM_MOTION_PAIRS
    ]

    eligible_results.sort(
        key=lambda item: (
            item["correlation"],
            item["longest_sequence"]
        ),
        reverse=True
    )

    if not eligible_results:

        print("No sufficiently long consecutive motion sequences.")
        print("MOTION RESULT: INSUFFICIENT")
        return None

    print("\nTOP MOTION CANDIDATES")

    for result in eligible_results[:10]:

        print("\nOffset:", result["offset_seconds"], "seconds")

        print(
            "Consecutive motion intervals:",
            result["longest_sequence"]
        )

        print(
            "Motion correlation:",
            round(result["correlation"], 3)
        )

    best = eligible_results[0]

    runner_up = (
        eligible_results[1]
        if len(eligible_results) > 1
        else None
    )

    print("\nMOTION BEST CANDIDATE")
    print("Offset:", best["offset_seconds"], "seconds")
    print("Consecutive intervals:", best["longest_sequence"])
    print("Correlation:", round(best["correlation"], 3))

    print("\nSupporting motion timestamps:")

    for pair in best["sequence"]:

        print(
            "Video 1:", pair["timestamp1"],
            "| Video 2:", pair["timestamp2"]
        )

    enough_correlation = (
        best["correlation"] >= MINIMUM_MOTION_CORRELATION
    )

    clearly_better = (
        runner_up is None
        or (
            best["correlation"] - runner_up["correlation"]
            >= MINIMUM_CORRELATION_MARGIN
        )
    )

    if enough_correlation and clearly_better:

        print("\nMOTION RESULT: SUPPORTING CANDIDATE")

    elif enough_correlation:

        print("\nMOTION RESULT: AMBIGUOUS")
        print("Another offset has a similar correlation.")

    else:

        print("\nMOTION RESULT: INSUFFICIENT")
        print("Motion correlation is below the required threshold.")

    return best


# ==========================================
# COMBINED INTERPRETATION
# ==========================================

def print_combined_interpretation(sift_result, motion_result):

    print("\n========== COMBINED INTERPRETATION ==========")

    if sift_result is None:
        print("SIFT/RANSAC: No usable candidate.")

    else:
        print(
            "SIFT/RANSAC candidate:",
            sift_result["offset_seconds"],
            "seconds"
        )

    if motion_result is None:
        print("Motion correlation: No usable candidate.")

    else:
        print(
            "Motion candidate:",
            motion_result["offset_seconds"],
            "seconds"
        )

    if sift_result is not None and motion_result is not None:

        if (
            sift_result["offset_seconds"]
            == motion_result["offset_seconds"]
        ):

            print("INTERPRETATION: Both methods suggest the same offset.")

        else:

            print("INTERPRETATION: The methods disagree.")
            print("Further investigation is required.")

    else:

        print("INTERPRETATION: Insufficient independent support.")

    print(
        "These methods provide visual indicators only. "
        "They do not prove synchronization or authenticity."
    )

    if sift_result is not None and motion_result is not None:
        if sift_result["offset_seconds"] != motion_result["offset_seconds"]:
            return "INCONCLUSIVE"
        if sift_result["longest_sequence"] < MINIMUM_CONSECUTIVE_PAIRS:
            return "ISOLATED MATCH"
        if (sift_result["longest_sequence"] >= MINIMUM_CONSECUTIVE_PAIRS
                and motion_result["longest_sequence"] >= MINIMUM_MOTION_PAIRS
                and motion_result["correlation"] >= MINIMUM_MOTION_CORRELATION):
            return "STABLE ALIGNMENT"
        return "MODERATE ALIGNMENT"
    if sift_result is not None:
        return "WEAK ALIGNMENT" if sift_result["longest_sequence"] >= MINIMUM_CONSECUTIVE_PAIRS else "ISOLATED MATCH"
    if motion_result is not None:
        return "WEAK ALIGNMENT"
    return "INSUFFICIENT DATA"


def _write_alignment_visualization(report, path):
    """Render candidate offsets on a shared axis without implying certainty."""
    image = np.full((300, 1200, 3), 250, dtype=np.uint8)
    cv2.putText(image, "Relative offset candidates (video2 = video1 + offset)",
                (35, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    low, high = report["tested_offset_range_seconds"]
    left, right = 180, 1120
    axis_y = 170
    cv2.line(image, (left, axis_y), (right, axis_y), (80, 80, 80), 2)
    for value in range(int(low), int(high) + 1, 10):
        x = left + int((value - low) / (high - low or 1) * (right - left))
        cv2.line(image, (x, axis_y - 7), (x, axis_y + 7), (80, 80, 80), 1)
        cv2.putText(image, str(value), (x - 12, axis_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1)
    for label, key, color, y in (("SIFT", "sift", (30, 90, 190), 100), ("Motion", "motion", (50, 140, 60), 235)):
        cv2.putText(image, label, (35, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        result = report.get(key)
        if result is None:
            cv2.putText(image, "No candidate", (left, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 100), 1)
        else:
            offset = result["offset_seconds"]
            x = left + int((offset - low) / (high - low or 1) * (right - left))
            cv2.circle(image, (x, y), 9, color, -1)
            cv2.putText(image, "{} s".format(offset), (min(x + 12, 1000), y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.putText(image, "Candidates are estimates; method disagreement means inconclusive.",
                (35, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (55, 55, 55), 1)
    if not cv2.imwrite(path, image):
        raise OSError("Could not write alignment visualization: " + path)


# ==========================================
# MAIN ALIGNMENT FUNCTION
# ==========================================

def find_timestamp_alignment(
    video1,
    video2,
    interval=DEFAULT_INTERVAL,
    max_offset_seconds=DEFAULT_MAX_OFFSET_SECONDS,
    output_dir=None,
    ffprobe_path=None
):

    names = [os.path.basename(video1), os.path.basename(video2)]
    labels = ["ABC" if "ABC" in name.upper() else "XYZ" if "XYZ" in name.upper() else None for name in names]
    if all(labels) and labels[0] != labels[1]:
        raise ValueError("Refusing to compare ABC recordings against XYZ recordings.")

    if not os.path.exists(video1):
        print("ERROR: First video not found.")
        return

    if not os.path.exists(video2):
        print("ERROR: Second video not found.")
        return

    if interval <= 0:
        print("ERROR: Sampling interval must be positive.")
        return

    if max_offset_seconds < 0:
        print("ERROR: Maximum offset cannot be negative.")
        return

    try:

        frames1, duration1 = extract_video_features(
            video1,
            interval
        )

        frames2, duration2 = extract_video_features(
            video2,
            interval
        )

        print("\n========== TRUSTVAULT TEMPORAL ANALYSIS ==========")

        print("Video 1 duration:", round(duration1, 2), "seconds")
        print("Video 2 duration:", round(duration2, 2), "seconds")

        print("Video 1 sampled frames:", len(frames1))
        print("Video 2 sampled frames:", len(frames2))

        print("Sampling interval:", interval, "seconds")
        print("Maximum offset search:", max_offset_seconds, "seconds")

        if len(frames1) < 2 or len(frames2) < 2:

            print("INSUFFICIENT VIDEO FRAMES")
            return {"assessment": "INSUFFICIENT DATA", "reason": "Fewer than two sampled frames."}

        sift_result = run_sift_alignment(
            frames1,
            frames2,
            interval,
            max_offset_seconds
        )

        motion_result = run_motion_alignment(
            frames1,
            frames2,
            interval,
            max_offset_seconds
        )

        assessment = print_combined_interpretation(
            sift_result,
            motion_result
        )

        print("\n==============================================")

        print(
            "WARNING: Visual and motion similarity are not "
            "proof of identical events, synchronization, "
            "or video authenticity."
        )

        print(
            "Different viewpoints, camera movement, lighting, "
            "and scene changes can affect both methods."
        )

        report = {
            "inputs": [os.path.abspath(video1), os.path.abspath(video2)],
            "filenames": names,
            "camera_pair": labels[0] if labels[0] == labels[1] and labels[0] else "UNSPECIFIED",
            "sampling_interval_seconds": interval,
            "tested_offset_range_seconds": [-max_offset_seconds, max_offset_seconds],
            "offset_sign_convention": "video2_time = video1_time + offset_seconds",
            "durations_seconds": [duration1, duration2],
            "sample_counts": [len(frames1), len(frames2)],
            "metadata": [analyze_video_metadata(video1, ffprobe_path), analyze_video_metadata(video2, ffprobe_path)],
            "sift": sift_result,
            "motion": motion_result,
            "assessment": assessment,
            "timestamp_interpretation": "Visual offset is relative, not a verified absolute recording start time.",
            "limitations": ["Embedded and filesystem timestamps are not verified recording times.", "Visual similarity does not prove authenticity or that cameras captured the same event."],
        }
        if output_dir:
            os.makedirs(output_dir, exist_ok=False)
            with open(os.path.join(output_dir, "alignment_report.json"), "w", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, default=str)
            with open(os.path.join(output_dir, "metadata_report.json"), "w", encoding="utf-8") as stream:
                json.dump({"inputs": report["inputs"], "camera_pair": report["camera_pair"],
                           "metadata": report["metadata"]}, stream, indent=2, default=str)
            timestamp_sources = []
            for filename, metadata in zip(names, report["metadata"]):
                timestamp_sources.append({
                    "filename": filename,
                    "embedded": metadata.get("creation_time_candidates", []),
                    "filesystem": metadata.get("filesystem_timestamps", {}),
                    "recording_start": {"value": None, "reliability": "UNKNOWN"},
                })
            with open(os.path.join(output_dir, "timestamp_sources.json"), "w", encoding="utf-8") as stream:
                json.dump(timestamp_sources, stream, indent=2, default=str)
            _write_alignment_visualization(report, os.path.join(output_dir, "alignment_offsets.png"))
            with open(os.path.join(output_dir, "offset_candidates.csv"), "w", newline="", encoding="utf-8") as stream:
                fields = ["method", "offset_seconds", "supporting_pairs", "longest_sequence", "correlation"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for method, result in (("SIFT", sift_result), ("motion", motion_result)):
                    if result:
                        writer.writerow({"method": method, **{key: result.get(key) for key in fields[1:]}})
        return report

    except Exception as error:

        print("ERROR:", error)
        return {"assessment": "INCONCLUSIVE", "error": str(error)}


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("========== TRUSTVAULT TIMESTAMP ALIGNMENT ==========")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    find_timestamp_alignment(
        video1,
        video2,
        interval=2,
        max_offset_seconds=30
    )
