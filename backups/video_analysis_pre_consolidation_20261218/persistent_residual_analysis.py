
import cv2
import numpy as np
import os


FB_ERROR_THRESHOLD = 1.5
RESIDUAL_THRESHOLD = 1.5
NUMBER_OF_TRANSITIONS = 5


def main():

    print("TRUSTVAULT PERSISTENT RESIDUAL ANALYSIS")

    video_path = input("Enter video path: ").strip().strip('"')

    if not os.path.exists(video_path):
        print("ERROR: Video file not found.")
        return

    try:
        start_time = float(
            input("Enter starting timestamp in seconds: ")
        )
    except ValueError:
        print("ERROR: Invalid timestamp.")
        return

    if start_time < 0:
        print("ERROR: Timestamp cannot be negative.")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        print("ERROR: Invalid video FPS.")
        cap.release()
        return

    start_frame = int(start_time * fps)

    if start_frame + NUMBER_OF_TRANSITIONS >= total_frames:
        print("ERROR: Not enough frames from this timestamp.")
        cap.release()
        return

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    success, previous_frame = cap.read()

    if not success:
        print("ERROR: Could not read starting frame.")
        cap.release()
        return

    previous_gray = cv2.cvtColor(
        previous_frame,
        cv2.COLOR_BGR2GRAY
    )

    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7
    )

    if points is None or len(points) < 3:
        print("ERROR: Not enough features detected.")
        cap.release()
        return

    points = points.reshape(-1, 2)

    # Keep the original ID of each feature
    track_ids = np.arange(len(points))

    # Store residual statistics separately for every track
    residual_sum = np.zeros(len(points))
    residual_max = np.zeros(len(points))
    high_residual_count = np.zeros(len(points), dtype=int)
    observation_count = np.zeros(len(points), dtype=int)

    successful_pairs = 0

    final_frame = None
    final_points = None

    print("\nInitial features detected:", len(points))
    print("Forward-backward threshold:", FB_ERROR_THRESHOLD, "pixels")
    print("Elevated residual threshold:", RESIDUAL_THRESHOLD, "pixels")
    print("Analyzing", NUMBER_OF_TRANSITIONS, "transitions...")

    for pair_number in range(1, NUMBER_OF_TRANSITIONS + 1):

        success, current_frame = cap.read()

        if not success:
            print("Could not read next frame.")
            break

        current_gray = cv2.cvtColor(
            current_frame,
            cv2.COLOR_BGR2GRAY
        )

        # Forward tracking
        forward_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            current_gray,
            points.reshape(-1, 1, 2),
            None
        )

        if forward_points is None or forward_status is None:
            print("Forward tracking failed.")
            break

        forward_points = forward_points.reshape(-1, 2)

        # Backward tracking
        backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            current_gray,
            previous_gray,
            forward_points.reshape(-1, 1, 2),
            None
        )

        if backward_points is None or backward_status is None:
            print("Backward tracking failed.")
            break

        backward_points = backward_points.reshape(-1, 2)

        forward_ok = forward_status.flatten() == 1
        backward_ok = backward_status.flatten() == 1

        fb_errors = np.linalg.norm(
            points - backward_points,
            axis=1
        )

        height, width = current_gray.shape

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

        valid_sum = residual_sum[valid]
        valid_max = residual_max[valid]
        valid_high_count = high_residual_count[valid]
        valid_observations = observation_count[valid]

        print("\n---------- FRAME PAIR", pair_number, "----------")
        print("Input tracks:", len(points))
        print("Validated tracks:", len(new_valid))
        print("Rejected tracks:", int(np.sum(~valid)))

        if len(old_valid) < 3:
            print("Not enough validated points for camera estimation.")
            break

        # Estimate camera movement using validated tracks
        matrix, mask = cv2.estimateAffinePartial2D(
            old_valid,
            new_valid,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0
        )

        if matrix is None or mask is None:
            print("Camera transformation estimation failed.")
            break

        if not np.all(np.isfinite(matrix)):
            print("Invalid camera transformation.")
            break

        predicted = cv2.transform(
            old_valid.reshape(-1, 1, 2),
            matrix
        ).reshape(-1, 2)

        residuals = np.linalg.norm(
            new_valid - predicted,
            axis=1
        )

        inliers = mask.flatten() == 1
        outliers = ~inliers

        # Update each surviving feature's residual history
        valid_sum += residuals
        valid_max = np.maximum(valid_max, residuals)

        valid_high_count += (
            residuals > RESIDUAL_THRESHOLD
        ).astype(int)

        valid_observations += 1

        successful_pairs += 1

        print("RANSAC inliers:", int(np.sum(inliers)))
        print("RANSAC outliers:", int(np.sum(outliers)))

        print(
            "Average residual:",
            round(float(np.mean(residuals)), 3),
            "pixels"
        )

        print(
            "Tracks with elevated residual:",
            int(np.sum(residuals > RESIDUAL_THRESHOLD))
        )

        # Carry the same surviving tracks into the next frame
        points = new_valid
        track_ids = valid_ids

        residual_sum = valid_sum
        residual_max = valid_max
        high_residual_count = valid_high_count
        observation_count = valid_observations

        previous_gray = current_gray

        final_frame = current_frame.copy()
        final_points = new_valid.copy()

    cap.release()

    print("\n========== PERSISTENT RESIDUAL SUMMARY ==========")

    print("Successful transitions:", successful_pairs)
    print("Remaining original tracks:", len(track_ids))

    if successful_pairs == 0 or len(track_ids) == 0:
        print("No usable trajectory results.")
        return

    average_residual = (
        residual_sum / np.maximum(observation_count, 1)
    )

    print(
        "Average residual across tracks:",
        round(float(np.mean(average_residual)), 3),
        "pixels"
    )

    print(
        "Maximum individual residual:",
        round(float(np.max(residual_max)), 3),
        "pixels"
    )

    print(
        "Tracks with elevated residual in 2 or more transitions:",
        int(np.sum(high_residual_count >= 2))
    )

    # Sort tracks by repeated elevated residual count
    order = np.lexsort((
        -average_residual,
        -high_residual_count
    ))

    print("\n---------- TOP 10 TRACKS ----------")

    print(
        "Track ID | Observations | Elevated Count | "
        "Average Residual | Maximum Residual"
    )

    for index in order[:10]:

        print(
            f"{track_ids[index]:8d} | "
            f"{observation_count[index]:12d} | "
            f"{high_residual_count[index]:14d} | "
            f"{average_residual[index]:16.3f} | "
            f"{residual_max[index]:15.3f}"
        )

    # Generate final visualization
    output = final_frame.copy()

    for point, high_count in zip(
        final_points,
        high_residual_count
    ):

        x, y = np.round(point).astype(int)

        if high_count >= 2:
            color = (255, 0, 255)  # Magenta
        elif high_count == 1:
            color = (0, 165, 255)  # Orange
        else:
            color = (0, 255, 0)  # Green

        cv2.circle(
            output,
            (x, y),
            4,
            color,
            2
        )

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "persistent_residual_analysis.jpg"
    )

    if cv2.imwrite(output_path, output):
        print("\nVisualization saved:", output_path)
    else:
        print("\nERROR: Could not save visualization.")

    print("\nVISUALIZATION LEGEND:")
    print("Green = No elevated residual observations")
    print("Orange = Elevated residual in one transition")
    print("Magenta = Elevated residual in two or more transitions")

    print("\nNOTE:")
    print("The same surviving tracks are analyzed over time.")
    print("Residual threshold is an experimental setting.")
    print("Repeated residuals do not prove object movement.")
    print("Results are not proof of video manipulation.")

    print("=================================================")


if __name__ == "__main__":
    main()
