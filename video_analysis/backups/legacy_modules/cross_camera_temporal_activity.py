
import cv2
import numpy as np


SAMPLE_INTERVAL = 0.5
MAX_LAG_SECONDS = 10
MIN_COMPARISON_SAMPLES = 20


def extract_activity(video_path, start_time):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Could not open:", video_path)
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps <= 0 or frame_count <= 0:
        print("ERROR: Invalid video information.")
        cap.release()
        return None

    duration = frame_count / fps

    if start_time < 0 or start_time >= duration:
        print("ERROR: Starting timestamp is outside the video.")
        cap.release()
        return None

    timestamps = np.arange(
        start_time,
        duration,
        SAMPLE_INTERVAL
    )

    previous_frame = None
    activity_values = []
    activity_times = []

    for timestamp in timestamps:

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp * 1000
        )

        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.resize(frame, (320, 180))

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        if previous_frame is not None:

            difference = cv2.absdiff(
                previous_frame,
                gray
            )

            activity = float(np.mean(difference))

            activity_values.append(activity)
            activity_times.append(timestamp)

        previous_frame = gray

    cap.release()

    return {
        "activity": np.array(activity_values),
        "times": np.array(activity_times),
        "duration": duration
    }


def calculate_correlation(first, second, lag):

    # Align both arrays according to the selected lag.

    if lag > 0:
        start_first = 0
        start_second = lag

    elif lag < 0:
        start_first = -lag
        start_second = 0

    else:
        start_first = 0
        start_second = 0

    # Calculate the available number of matching samples.

    available_first = len(first) - start_first
    available_second = len(second) - start_second

    comparison_length = min(
        available_first,
        available_second
    )

    if comparison_length < MIN_COMPARISON_SAMPLES:
        return None

    # Extract equal-length arrays.

    a = first[
        start_first:start_first + comparison_length
    ]

    b = second[
        start_second:start_second + comparison_length
    ]

    # Final safety check.

    if len(a) != len(b):
        return None

    if len(a) < MIN_COMPARISON_SAMPLES:
        return None

    # Avoid invalid correlation calculations.

    if np.std(a) < 0.000001 or np.std(b) < 0.000001:
        return None

    correlation = np.corrcoef(a, b)[0, 1]

    if not np.isfinite(correlation):
        return None

    return float(correlation)


def main():

    print("=" * 55)
    print("TRUSTVAULT CROSS-CAMERA TEMPORAL ACTIVITY")
    print("=" * 55)

    video1_path = input(
        "Enter first video path: "
    ).strip().strip('"')

    video2_path = input(
        "Enter second video path: "
    ).strip().strip('"')

    try:

        start1 = float(
            input("Enter first video starting timestamp: ")
        )

        start2 = float(
            input("Enter second video starting timestamp: ")
        )

    except ValueError:

        print("ERROR: Enter valid timestamps.")
        return

    print("\nExtracting activity from Camera 1...")

    result1 = extract_activity(
        video1_path,
        start1
    )

    if result1 is None:
        return

    print("Extracting activity from Camera 2...")

    result2 = extract_activity(
        video2_path,
        start2
    )

    if result2 is None:
        return

    activity1 = result1["activity"]
    activity2 = result2["activity"]

    print("\n========== EXTRACTION SUMMARY ==========")

    print(
        "Camera 1 activity samples:",
        len(activity1)
    )

    print(
        "Camera 2 activity samples:",
        len(activity2)
    )

    print(
        "Sampling interval:",
        SAMPLE_INTERVAL,
        "seconds"
    )

    if (
        len(activity1) < MIN_COMPARISON_SAMPLES
        or len(activity2) < MIN_COMPARISON_SAMPLES
    ):

        print("ERROR: Videos are too short for comparison.")
        return

    max_lag = int(
        MAX_LAG_SECONDS / SAMPLE_INTERVAL
    )

    results = []

    for lag in range(-max_lag, max_lag + 1):

        correlation = calculate_correlation(
            activity1,
            activity2,
            lag
        )

        if correlation is not None:
            results.append((lag, correlation))

    if not results:

        print(
            "No reliable activity correlation could be calculated."
        )

        return

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    best_lag, best_correlation = results[0]

    print("\n========== CORRELATION RESULTS ==========")

    for lag, correlation in results[:5]:

        offset = lag * SAMPLE_INTERVAL

        print(
            f"Offset: {offset:+.2f} seconds | "
            f"Correlation: {correlation:.4f}"
        )

    print("\n========== BEST RESULT ==========")

    print(
        "Best relative time offset:",
        f"{best_lag * SAMPLE_INTERVAL:+.2f} seconds"
    )

    print(
        "Activity correlation:",
        f"{best_correlation:.4f}"
    )

    print("\nNOTE:")

    print(
        "This compares changes in visual activity over time."
    )

    print(
        "It does not identify the same person or object."
    )

    print(
        "Different camera views can produce different activity scores."
    )

    print(
        "Lighting changes and camera movement can affect correlation."
    )

    print(
        "A high correlation does not prove the videos are authentic."
    )

    print(
        "A low correlation does not prove the videos show different events."
    )

    print(
        "Results are experimental, not proof of manipulation."
    )

    print("=" * 55)


if __name__ == "__main__":
    main()
