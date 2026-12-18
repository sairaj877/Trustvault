
import cv2
import numpy as np
import os


def main():

    print("TRUSTVAULT PERSISTENT FEATURE TRACKING")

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

    # Five transitions require six frames
    if start_frame + 5 >= total_frames:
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

    # Detect features only once in the starting frame
    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7
    )

    if points is None or len(points) < 3:
        print("ERROR: Not enough starting features.")
        cap.release()
        return

    points = points.reshape(-1, 2)

    # Give each original feature a unique ID
    track_ids = np.arange(len(points))

    # Store accumulated residual movement for each track
    cumulative_residual = np.zeros(len(points))

    print("\nInitial features detected:", len(points))
    print("Tracking the same features across 5 transitions...")

    final_mask = None
    final_predicted = None
    final_current = None
    final_frame = None

    successful_pairs = 0

    for pair_number in range(1, 6):

        success, current_frame = cap.read()

        if not success:
            print("Could not read next frame.")
            break

        current_gray = cv2.cvtColor(
            current_frame,
            cv2.COLOR_BGR2GRAY
        )

        # Track existing points into the next frame
        new_points, status, error = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            current_gray,
            points.reshape(-1, 1, 2),
            None
        )

        if new_points is None or status is None:
            print("Tracking failed at pair:", pair_number)
            break

        # Keep successfully tracked points
        valid = status.flatten() == 1

        old_valid = points[valid]
        new_valid = new_points.reshape(-1, 2)[valid]

        ids_valid = track_ids[valid]
        cumulative_valid = cumulative_residual[valid]

        if len(old_valid) < 3:
            print("Not enough tracked points at pair:", pair_number)
            break

        # Estimate camera transformation
        matrix, mask = cv2.estimateAffinePartial2D(
            old_valid,
            new_valid,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0
        )

        if matrix is None or mask is None:
            print("Camera estimation failed at pair:", pair_number)
            break

        if not np.all(np.isfinite(matrix)):
            print("Invalid transformation at pair:", pair_number)
            break

        predicted = cv2.transform(
            old_valid.reshape(-1, 1, 2),
            matrix
        ).reshape(-1, 2)

        # Residual movement for each surviving track
        residuals = new_valid - predicted

        residual_magnitudes = np.linalg.norm(
            residuals,
            axis=1
        )

        camera_magnitudes = np.linalg.norm(
            predicted - old_valid,
            axis=1
        )

        inliers = mask.flatten() == 1
        outliers = ~inliers

        # Update accumulated residual for surviving tracks
        cumulative_valid += residual_magnitudes

        successful_pairs += 1

        print("\n---------- PAIR", pair_number, "----------")

        print("Surviving original tracks:", len(new_valid))
        print("RANSAC inliers:", int(np.sum(inliers)))
        print("RANSAC outliers:", int(np.sum(outliers)))

        print(
            "Average camera displacement:",
            round(float(np.mean(camera_magnitudes)), 2),
            "pixels"
        )

        print(
            "Average residual movement:",
            round(float(np.mean(residual_magnitudes)), 2),
            "pixels"
        )

        print(
            "Average accumulated residual:",
            round(float(np.mean(cumulative_valid)), 2),
            "pixels"
        )

        # Prepare data for the next transition
        points = new_valid
        track_ids = ids_valid
        cumulative_residual = cumulative_valid

        previous_gray = current_gray

        final_mask = inliers.copy()
        final_predicted = predicted.copy()
        final_current = new_valid.copy()
        final_frame = current_frame.copy()

    cap.release()

    print("\n========== TRAJECTORY SUMMARY ==========")

    print("Successful frame transitions:", successful_pairs)
    print("Original features:", len(cumulative_residual))
    print("Surviving tracks:", len(track_ids))

    if len(cumulative_residual) > 0:

        print(
            "Average accumulated residual:",
            round(float(np.mean(cumulative_residual)), 2),
            "pixels"
        )

        print(
            "Maximum accumulated residual:",
            round(float(np.max(cumulative_residual)), 2),
            "pixels"
        )

    if successful_pairs > 0:

        output = final_frame.copy()

        for predicted_point, current_point, is_inlier in zip(
            final_predicted,
            final_current,
            final_mask
        ):

            x, y = np.round(current_point).astype(int)
            px, py = np.round(predicted_point).astype(int)

            if is_inlier:

                # Green: RANSAC inlier
                cv2.circle(
                    output,
                    (x, y),
                    3,
                    (0, 255, 0),
                    -1
                )

            else:

                # Orange: RANSAC outlier
                cv2.circle(
                    output,
                    (x, y),
                    5,
                    (0, 165, 255),
                    2
                )

            # Red arrow: residual movement in final pair
            cv2.arrowedLine(
                output,
                (px, py),
                (x, y),
                (0, 0, 255),
                2,
                tipLength=0.3
            )

        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "persistent_feature_tracking.jpg"
        )

        if cv2.imwrite(output_path, output):
            print("\nVisualization saved:", output_path)
        else:
            print("\nERROR: Could not save visualization.")

    print("\nNOTE:")
    print("The same original features are tracked across frames.")
    print("Lost tracks are excluded from later comparisons.")
    print("Accumulated residual is the sum of per-frame")
    print("residual magnitudes for each surviving track.")
    print("It is not a physical distance or proof of object motion.")
    print("RANSAC outliers are not automatically moving objects.")

    print("==========================================")


if __name__ == "__main__":
    main()
