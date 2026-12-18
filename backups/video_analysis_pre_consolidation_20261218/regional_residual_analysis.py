
import os
import csv
from datetime import datetime

import cv2
import numpy as np


# =====================================
# CONFIGURATION
# =====================================

GRID_ROWS = 3
GRID_COLS = 3

MAXIMUM_FEATURES = 500
MINIMUM_VALID_TRACKS = 8
MINIMUM_RANSAC_INLIERS = 6

FB_ERROR_THRESHOLD = 1.5
RESIDUAL_THRESHOLD = 1.5
RANSAC_THRESHOLD = 3.0

FEATURE_QUALITY = 0.01
FEATURE_MIN_DISTANCE = 7
FEATURE_BLOCK_SIZE = 7
FEATURE_REPLENISH_DISTANCE = 10

HIGH_MINIMUM_UNIQUE_TRACKS = 30
MODERATE_MINIMUM_UNIQUE_TRACKS = 10

HIGH_MINIMUM_TRANSITION_COVERAGE = 0.70
MODERATE_MINIMUM_TRANSITION_COVERAGE = 0.40

HIGH_MINIMUM_INLIER_RATIO = 0.70
MODERATE_MINIMUM_INLIER_RATIO = 0.40

REGION_NAMES = [
    ["Upper Left", "Upper Centre", "Upper Right"],
    ["Middle Left", "Centre", "Middle Right"],
    ["Lower Left", "Lower Centre", "Lower Right"]
]


# =====================================
# REGION HELPERS
# =====================================

def get_region(x, y, width, height):

    col = min(
        max(int(x * GRID_COLS / width), 0),
        GRID_COLS - 1
    )

    row = min(
        max(int(y * GRID_ROWS / height), 0),
        GRID_ROWS - 1
    )

    return row, col, REGION_NAMES[row][col]


def create_region_data():

    data = {}

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            data[(row, col)] = {
                "name": REGION_NAMES[row][col],

                "track_observations": 0,
                "inlier_observations": 0,
                "elevated_observations": 0,
                "residual_sum": 0.0,

                "brightness_absolute_sum": 0.0,
                "brightness_signed_sum": 0.0,
                "brightness_samples": 0,

                "tracks": set(),
                "persistent_tracks": set(),
                "transitions": set()
            }

    return data


def create_transition_region_data():

    data = {}

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            data[(row, col)] = {
                "name": REGION_NAMES[row][col],

                "track_observations": 0,
                "inlier_observations": 0,
                "elevated_observations": 0,
                "residual_sum": 0.0,

                "tracks": set(),
                "repeated_tracks": set()
            }

    return data


# =====================================
# REGIONAL BRIGHTNESS ANALYSIS
# =====================================

def calculate_brightness_changes(
    previous_gray,
    current_gray
):

    difference = cv2.absdiff(
        previous_gray,
        current_gray
    )

    signed_difference = (
        current_gray.astype(np.float32) -
        previous_gray.astype(np.float32)
    )

    height, width = previous_gray.shape

    results = {}

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            x1 = int(col * width / GRID_COLS)
            x2 = int((col + 1) * width / GRID_COLS)

            y1 = int(row * height / GRID_ROWS)
            y2 = int((row + 1) * height / GRID_ROWS)

            absolute_region = difference[y1:y2, x1:x2]
            signed_region = signed_difference[y1:y2, x1:x2]

            results[(row, col)] = {
                "absolute": float(np.mean(absolute_region)),
                "signed": float(np.mean(signed_region))
            }

    return results


def record_brightness_once_per_region(
    region_data,
    brightness_changes,
    transition_number
):

    for key, brightness in brightness_changes.items():

        region = region_data[key]

        region["brightness_absolute_sum"] += (
            brightness["absolute"]
        )

        region["brightness_signed_sum"] += (
            brightness["signed"]
        )

        region["brightness_samples"] += 1


# =====================================
# FEATURE DETECTION AND REPLENISHMENT
# =====================================

def detect_new_features(gray, existing_points):

    remaining = MAXIMUM_FEATURES - len(existing_points)

    if remaining <= 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    height, width = gray.shape

    mask = np.full(
        (height, width),
        255,
        dtype=np.uint8
    )

    for point in existing_points:

        x, y = np.round(point).astype(int)

        cv2.circle(
            mask,
            (x, y),
            FEATURE_REPLENISH_DISTANCE,
            0,
            -1
        )

    detected = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=remaining,
        qualityLevel=FEATURE_QUALITY,
        minDistance=FEATURE_MIN_DISTANCE,
        blockSize=FEATURE_BLOCK_SIZE,
        mask=mask
    )

    if detected is None:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    return detected.reshape(-1, 2)


# =====================================
# RELIABILITY CLASSIFICATION
# =====================================

def classify_reliability(
    inlier_ratio,
    unique_tracks,
    transition_coverage
):

    if (
        unique_tracks >= HIGH_MINIMUM_UNIQUE_TRACKS and
        transition_coverage >= HIGH_MINIMUM_TRANSITION_COVERAGE and
        inlier_ratio >= HIGH_MINIMUM_INLIER_RATIO
    ):

        return "HIGH"

    if (
        unique_tracks >= MODERATE_MINIMUM_UNIQUE_TRACKS and
        transition_coverage >= MODERATE_MINIMUM_TRANSITION_COVERAGE and
        inlier_ratio >= MODERATE_MINIMUM_INLIER_RATIO
    ):

        return "MODERATE"

    return "LOW"


# =====================================
# VISUALIZATION
# =====================================

def create_visualization(
    frame,
    points,
    track_ids,
    track_history,
    output_path
):

    output = frame.copy()

    height, width = output.shape[:2]

    # Draw tracked feature points.

    for point, track_id in zip(points, track_ids):

        x, y = np.round(point).astype(int)

        history = track_history.get(
            int(track_id),
            {}
        )

        high_count = history.get(
            "high_count",
            0
        )

        if high_count >= 2:
            color = (255, 0, 255)

        elif high_count == 1:
            color = (0, 165, 255)

        else:
            color = (0, 255, 0)

        cv2.circle(
            output,
            (x, y),
            3,
            color,
            -1
        )

    # Draw nine regions.

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            x1 = int(col * width / GRID_COLS)
            x2 = int((col + 1) * width / GRID_COLS)

            y1 = int(row * height / GRID_ROWS)
            y2 = int((row + 1) * height / GRID_ROWS)

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                1
            )

            x = x1 + 8
            y = y1 + 20

            cv2.putText(
                output,
                REGION_NAMES[row][col],
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1
            )

    if not cv2.imwrite(output_path, output):

        raise RuntimeError(
            "Could not save regional visualization."
        )


# =====================================
# TIME-SERIES ROW GENERATION
# =====================================

def create_time_series_rows(
    transition_data,
    brightness_changes,
    pair_number,
    start_timestamp,
    end_timestamp
):

    rows = []

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            key = (row, col)

            region = transition_data[key]

            observations = region["track_observations"]

            unique_tracks = len(region["tracks"])

            inlier_observations = (
                region["inlier_observations"]
            )

            elevated_observations = (
                region["elevated_observations"]
            )

            repeated_tracks = len(
                region["repeated_tracks"]
            )

            inlier_ratio = (
                inlier_observations / observations
                if observations > 0 else 0.0
            )

            average_residual = (
                region["residual_sum"] / observations
                if observations > 0 else 0.0
            )

            brightness = brightness_changes[key]

            # A transition has one brightness sample
            # for every region.

            reliability = classify_reliability(
                inlier_ratio,
                unique_tracks,
                1.0 if observations > 0 else 0.0
            )

            rows.append({

                "Transition": pair_number,

                "Start Time Seconds": round(
                    start_timestamp, 3
                ),

                "End Time Seconds": round(
                    end_timestamp, 3
                ),

                "Region": region["name"],

                "Track Observations": observations,

                "Unique Tracks": unique_tracks,

                "Inlier Observations": inlier_observations,

                "Elevated Residual Observations": (
                    elevated_observations
                ),

                "Repeated Elevated Tracks": repeated_tracks,

                "RANSAC Inlier Ratio": round(
                    inlier_ratio, 4
                ),

                "Average Residual Pixels": round(
                    average_residual, 4
                ),

                "Absolute Brightness Difference": round(
                    brightness["absolute"], 4
                ),

                "Signed Brightness Difference": round(
                    brightness["signed"], 4
                ),

                "Tracking Reliability": reliability

            })

    return rows


# =====================================
# MAIN ANALYSIS
# =====================================

def main():

    print("\n========== TRUSTVAULT REGIONAL ANALYSIS ==========")

    video_path = input(
        "Enter video path: "
    ).strip().strip('"')

    if not os.path.isfile(video_path):

        print("ERROR: Video file not found.")
        return

    try:

        start_time = float(
            input("Enter starting timestamp in seconds: ")
        )

        duration = float(
            input("Enter analysis duration in seconds: ")
        )

        interval = float(
            input("Enter sampling interval in seconds: ")
        )

    except ValueError:

        print("ERROR: Enter valid numeric values.")
        return

    if (
        not np.isfinite(start_time) or
        not np.isfinite(duration) or
        not np.isfinite(interval) or
        start_time < 0 or
        duration <= 0 or
        interval <= 0
    ):

        print("ERROR: Invalid time settings.")
        return

    if duration < interval:

        print(
            "ERROR: Duration must be at least "
            "one sampling interval."
        )

        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("ERROR: Could not open video.")
        return

    try:

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if not np.isfinite(fps) or fps <= 0:

            print("ERROR: Invalid video FPS.")
            return

        video_duration = total_frames / fps
        end_time = start_time + duration

        if end_time > video_duration:

            print(
                "ERROR: Requested analysis exceeds "
                "video duration."
            )

            print(
                "Video duration:",
                round(video_duration, 2),
                "seconds"
            )

            return

        number_of_transitions = int(
            duration // interval
        )

        if number_of_transitions < 1:

            print("ERROR: No transitions to analyse.")
            return

        # Read initial frame.

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            start_time * 1000
        )

        success, previous_frame = cap.read()

        if not success:

            print("ERROR: Could not read starting frame.")
            return

        previous_gray = cv2.cvtColor(
            previous_frame,
            cv2.COLOR_BGR2GRAY
        )

        height, width = previous_gray.shape

        points = cv2.goodFeaturesToTrack(
            previous_gray,
            maxCorners=MAXIMUM_FEATURES,
            qualityLevel=FEATURE_QUALITY,
            minDistance=FEATURE_MIN_DISTANCE,
            blockSize=FEATURE_BLOCK_SIZE
        )

        if points is None:

            print("ERROR: No initial features detected.")
            return

        points = points.reshape(-1, 2)

        if len(points) < MINIMUM_VALID_TRACKS:

            print("ERROR: Not enough initial features.")
            return

        next_track_id = len(points)

        track_ids = np.arange(
            len(points),
            dtype=int
        )

        track_history = {}

        for track_id in track_ids:

            track_history[int(track_id)] = {
                "observations": 0,
                "high_count": 0
            }

        region_data = create_region_data()

        successful_pairs = 0
        failed_pairs = 0

        time_series_rows = []

        final_frame = previous_frame.copy()
        final_points = points.copy()
        final_track_ids = track_ids.copy()

        print("\nInitial features:", len(points))
        print("Video duration:", round(video_duration, 2))
        print("Analysis start:", start_time)
        print("Analysis end:", end_time)
        print("Sampling interval:", interval)
        print("Planned transitions:", number_of_transitions)

        # =====================================
        # SEQUENCE PROCESSING
        # =====================================

        for pair_number in range(
            1,
            number_of_transitions + 1
        ):

            previous_time = (
                start_time + (pair_number - 1) * interval
            )

            current_time = (
                start_time + pair_number * interval
            )

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                current_time * 1000
            )

            success, current_frame = cap.read()

            if not success:

                print(
                    "\nCould not read frame at",
                    current_time,
                    "seconds."
                )

                failed_pairs += 1
                break

            current_gray = cv2.cvtColor(
                current_frame,
                cv2.COLOR_BGR2GRAY
            )

            current_height, current_width = (
                current_gray.shape
            )

            if (
                current_width != width or
                current_height != height
            ):

                print("ERROR: Frame dimensions changed.")
                failed_pairs += 1
                break

            if len(points) < MINIMUM_VALID_TRACKS:

                print(
                    "\nNot enough tracking points at",
                    current_time,
                    "seconds."
                )

                failed_pairs += 1
                break

            # Forward optical flow.

            forward_points, forward_status, _ = (
                cv2.calcOpticalFlowPyrLK(
                    previous_gray,
                    current_gray,
                    points.reshape(-1, 1, 2),
                    None
                )
            )

            if (
                forward_points is None or
                forward_status is None
            ):

                print("Forward tracking failed.")
                failed_pairs += 1
                break

            forward_points = forward_points.reshape(-1, 2)

            # Backward optical flow.

            backward_points, backward_status, _ = (
                cv2.calcOpticalFlowPyrLK(
                    current_gray,
                    previous_gray,
                    forward_points.reshape(-1, 1, 2),
                    None
                )
            )

            if (
                backward_points is None or
                backward_status is None
            ):

                print("Backward tracking failed.")
                failed_pairs += 1
                break

            backward_points = backward_points.reshape(-1, 2)

            forward_ok = (
                forward_status.flatten() == 1
            )

            backward_ok = (
                backward_status.flatten() == 1
            )

            fb_errors = np.linalg.norm(
                points - backward_points,
                axis=1
            )

            inside_frame = (
                (forward_points[:, 0] >= 0) &
                (forward_points[:, 0] < width) &
                (forward_points[:, 1] >= 0) &
                (forward_points[:, 1] < height)
            )

            valid = (
                forward_ok &
                backward_ok &
                inside_frame &
                np.isfinite(fb_errors) &
                (fb_errors <= FB_ERROR_THRESHOLD)
            )

            old_valid = points[valid]
            new_valid = forward_points[valid]

            valid_ids = track_ids[valid]

            print(
                "\n---------- TRANSITION",
                pair_number,
                "----------"
            )

            print(
                "Time:",
                round(previous_time, 2),
                "to",
                round(current_time, 2),
                "seconds"
            )

            print("Input tracks:", len(points))
            print("Validated tracks:", len(new_valid))

            print(
                "Rejected tracks:",
                int(np.sum(~valid))
            )

            if len(new_valid) < MINIMUM_VALID_TRACKS:

                print("Not enough validated tracks.")
                failed_pairs += 1
                break

            # Estimate dominant camera movement.

            matrix, mask = cv2.estimateAffinePartial2D(
                old_valid,
                new_valid,
                method=cv2.RANSAC,
                ransacReprojThreshold=RANSAC_THRESHOLD
            )

            if matrix is None or mask is None:

                print("Camera transformation estimation failed.")
                failed_pairs += 1
                break

            if not np.all(np.isfinite(matrix)):

                print("Invalid camera transformation.")
                failed_pairs += 1
                break

            inlier_mask = mask.flatten().astype(bool)

            inlier_count = int(
                np.sum(inlier_mask)
            )

            if inlier_count < MINIMUM_RANSAC_INLIERS:

                print("Not enough RANSAC inliers.")
                failed_pairs += 1
                break

            predicted = cv2.transform(
                old_valid.reshape(-1, 1, 2),
                matrix
            ).reshape(-1, 2)

            residuals = np.linalg.norm(
                new_valid - predicted,
                axis=1
            )

            if not np.all(np.isfinite(residuals)):

                print("Invalid residual values.")
                failed_pairs += 1
                break

            inlier_ratio = (
                inlier_count / len(new_valid)
            )

            # Calculate brightness once per region.

            brightness_changes = calculate_brightness_changes(
                previous_gray,
                current_gray
            )

            record_brightness_once_per_region(
                region_data,
                brightness_changes,
                pair_number
            )

            # Create fresh statistics for this transition.

            transition_data = create_transition_region_data()

            elevated_count = 0

            # =====================================
            # REGIONAL TRACK STATISTICS
            # =====================================

            for index, point in enumerate(new_valid):

                track_id = int(valid_ids[index])

                residual = float(residuals[index])

                is_inlier = bool(inlier_mask[index])

                row, col, _ = get_region(
                    point[0],
                    point[1],
                    width,
                    height
                )

                key = (row, col)

                region = region_data[key]
                transition_region = transition_data[key]

                history = track_history[track_id]

                history["observations"] += 1

                region["track_observations"] += 1
                region["residual_sum"] += residual
                region["tracks"].add(track_id)
                region["transitions"].add(pair_number)

                transition_region["track_observations"] += 1
                transition_region["residual_sum"] += residual
                transition_region["tracks"].add(track_id)

                if is_inlier:

                    region["inlier_observations"] += 1

                    transition_region["inlier_observations"] += 1

                if residual > RESIDUAL_THRESHOLD:

                    history["high_count"] += 1

                    region["elevated_observations"] += 1

                    transition_region[
                        "elevated_observations"
                    ] += 1

                    elevated_count += 1

                    if history["high_count"] >= 2:

                        region["persistent_tracks"].add(
                            track_id
                        )

                        transition_region[
                            "repeated_tracks"
                        ].add(track_id)

            # Add nine time-series rows for this
            # successful transition.

            time_series_rows.extend(
                create_time_series_rows(
                    transition_data,
                    brightness_changes,
                    pair_number,
                    previous_time,
                    current_time
                )
            )

            successful_pairs += 1

            print("RANSAC inliers:", inlier_count)
            print("Inlier ratio:", round(inlier_ratio, 3))

            print(
                "Average residual:",
                round(float(np.mean(residuals)), 3),
                "pixels"
            )

            print(
                "Elevated residual observations:",
                elevated_count
            )

            # =====================================
            # REPLENISH LOST FEATURES
            # =====================================

            points = new_valid.copy()
            track_ids = valid_ids.copy()

            new_features = detect_new_features(
                current_gray,
                points
            )

            if len(new_features) > 0:

                new_ids = np.arange(
                    next_track_id,
                    next_track_id + len(new_features),
                    dtype=int
                )

                for track_id in new_ids:

                    track_history[int(track_id)] = {
                        "observations": 0,
                        "high_count": 0
                    }

                next_track_id += len(new_features)

                points = np.vstack(
                    (points, new_features)
                )

                track_ids = np.concatenate(
                    (track_ids, new_ids)
                )

            print(
                "New features added:",
                len(new_features)
            )

            print(
                "Tracks for next transition:",
                len(points)
            )

            previous_gray = current_gray

            final_frame = current_frame.copy()
            final_points = points.copy()
            final_track_ids = track_ids.copy()

        # =====================================
        # FINAL RESULTS
        # =====================================

        if successful_pairs == 0:

            print("\nNo usable analysis results.")
            return

        output_folder = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "regional_sequence_results_" +
            datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )

        os.makedirs(
            output_folder,
            exist_ok=True
        )

        summary_csv_path = os.path.join(
            output_folder,
            "regional_sequence_summary.csv"
        )

        time_series_csv_path = os.path.join(
            output_folder,
            "regional_time_series.csv"
        )

        image_path = os.path.join(
            output_folder,
            "regional_sequence_visualization.jpg"
        )

        print("\n========== REGIONAL RESULTS ==========")

        print("Successful transitions:", successful_pairs)
        print("Failed transitions:", failed_pairs)

        print(
            "\nRegion | Observations | Unique Tracks | "
            "Repeated Tracks | Inlier Ratio | "
            "Transition Coverage | Avg Residual | "
            "Brightness Difference | Reliability"
        )

        csv_rows = []

        for row in range(GRID_ROWS):

            for col in range(GRID_COLS):

                region = region_data[(row, col)]

                observations = region["track_observations"]

                inlier_observations = (
                    region["inlier_observations"]
                )

                inlier_ratio = (
                    inlier_observations / observations
                    if observations > 0 else 0.0
                )

                average_residual = (
                    region["residual_sum"] / observations
                    if observations > 0 else 0.0
                )

                brightness_samples = (
                    region["brightness_samples"]
                )

                average_absolute_brightness = (
                    region["brightness_absolute_sum"] /
                    brightness_samples
                    if brightness_samples > 0 else 0.0
                )

                average_signed_brightness = (
                    region["brightness_signed_sum"] /
                    brightness_samples
                    if brightness_samples > 0 else 0.0
                )

                unique_tracks = len(region["tracks"])

                persistent_tracks = len(
                    region["persistent_tracks"]
                )

                transitions_observed = len(
                    region["transitions"]
                )

                transition_coverage = (
                    transitions_observed / successful_pairs
                    if successful_pairs > 0 else 0.0
                )

                reliability = classify_reliability(
                    inlier_ratio,
                    unique_tracks,
                    transition_coverage
                )

                print(
                    f"{region['name']:15s} | "
                    f"{observations:12d} | "
                    f"{unique_tracks:13d} | "
                    f"{persistent_tracks:15d} | "
                    f"{inlier_ratio:11.3f} | "
                    f"{transition_coverage:19.3f} | "
                    f"{average_residual:12.3f} | "
                    f"{average_absolute_brightness:22.3f} | "
                    f"{reliability}"
                )

                csv_rows.append({

                    "Region": region["name"],

                    "Track Observations": observations,

                    "Unique Tracks": unique_tracks,

                    "Repeated Elevated Tracks": persistent_tracks,

                    "Elevated Residual Observations": (
                        region["elevated_observations"]
                    ),

                    "RANSAC Inlier Ratio": round(
                        inlier_ratio, 4
                    ),

                    "Transitions Observed": transitions_observed,

                    "Transition Coverage": round(
                        transition_coverage, 4
                    ),

                    "Average Residual Pixels": round(
                        average_residual, 4
                    ),

                    "Brightness Samples": brightness_samples,

                    "Average Absolute Brightness Difference": round(
                        average_absolute_brightness, 4
                    ),

                    "Average Signed Brightness Difference": round(
                        average_signed_brightness, 4
                    ),

                    "Reliability": reliability
                })

        # =====================================
        # SAVE SUMMARY CSV
        # =====================================

        with open(
            summary_csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(csv_rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(csv_rows)

        # =====================================
        # SAVE TIME-SERIES CSV
        # =====================================

        if time_series_rows:

            with open(
                time_series_csv_path,
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(time_series_rows[0].keys())
                )

                writer.writeheader()
                writer.writerows(time_series_rows)

        # =====================================
        # SAVE VISUALIZATION
        # =====================================

        create_visualization(
            final_frame,
            final_points,
            final_track_ids,
            track_history,
            image_path
        )

        print("\n========== OUTPUT FILES ==========")

        print("Results folder:", output_folder)

        print("Summary CSV:", summary_csv_path)

        print("Time-series CSV:", time_series_csv_path)

        print(
            "Time-series rows:",
            len(time_series_rows)
        )

        print("Visualization:", image_path)

        print("\nVISUALIZATION LEGEND:")
        print("Green = No repeated elevated residual")
        print("Orange = Elevated residual in one transition")
        print("Magenta = Elevated residual in 2 or more transitions")
        print("White lines = Nine image regions")

        print("\nRELIABILITY LEGEND:")
        print("HIGH = Strong track count, coverage and inlier ratio")
        print("MODERATE = Acceptable but limited tracking support")
        print("LOW = Insufficient tracking support")

        print("\nIMPORTANT NOTES:")
        print("1. Brightness is measured once per region per successful transition.")
        print("2. Absolute brightness difference measures change magnitude.")
        print("3. Signed brightness difference indicates average brightening or darkening.")
        print("4. Brightness changes do not prove their cause.")
        print("5. Elevated residuals do not automatically identify moving objects.")
        print("6. Reliability describes tracking support, not event authenticity.")
        print("7. Regions use each video's own image coordinates.")
        print("8. Time-series rows describe image regions, not matched physical locations.")
        print("9. Results do not prove shared activity or manipulation.")

        print("\n===================================")

    finally:

        cap.release()


if __name__ == "__main__":
    main()
