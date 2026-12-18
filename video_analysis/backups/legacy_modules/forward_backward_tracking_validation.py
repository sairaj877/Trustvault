
import cv2
import numpy as np
import os


FB_ERROR_THRESHOLD = 1.5


def main():

    print("TRUSTVAULT FORWARD-BACKWARD TRACKING VALIDATION")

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
    track_ids = np.arange(len(points))
    cumulative_residual = np.zeros(len(points))

    print("\nInitial features detected:", len(points))
    print("Forward-backward threshold:", FB_ERROR_THRESHOLD, "pixels")
    print("Analyzing 5 consecutive frame transitions...")

    successful_pairs = 0
    total_rejected = 0

    final_frame = None
    final_inliers = None
    final_outliers = None
    final_rejected = None
    final_predictions = None
    final_valid_points = None

    for pair_number in range(1, 6):

        success, current_frame = cap.read()

        if not success:
            print("Could not read next frame.")
            break

        current_gray = cv2.cvtColor(
            current_frame,
            cv2.COLOR_BGR2GRAY
        )

        # Forward tracking: previous frame to current frame
        forward_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            current_gray,
            points.reshape(-1, 1, 2),
            None
        )

        if forward_points is None or forward_status is None:
            print("Forward tracking failed at pair:", pair_number)
            break

        forward_points = forward_points.reshape(-1, 2)

        # Backward tracking: current frame back to previous frame
        backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            current_gray,
            previous_gray,
            forward_points.reshape(-1, 1, 2),
            None
        )

        if backward_points is None or backward_status is None:
            print("Backward tracking failed at pair:", pair_number)
            break

        backward_points = backward_points.reshape(-1, 2)

        forward_ok = forward_status.flatten() == 1
        backward_ok = backward_status.flatten() == 1

        # Calculate forward-backward tracking error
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

        rejected = ~valid

        valid_old = points[valid]
        valid_new = forward_points[valid]

        valid_ids = track_ids[valid]
        valid_cumulative = cumulative_residual[valid]

        rejected_points = forward_points[rejected]

        rejected_count = int(np.sum(rejected))
        total_rejected += rejected_count

        print("\n---------- FRAME PAIR", pair_number, "----------")

        print("Input tracks:", len(points))
        print("Accepted tracks:", len(valid_new))
        print("Rejected tracks:", rejected_count)

        if np.any(valid):
            print(
                "Average forward-backward error:",
                round(float(np.mean(fb_errors[valid])), 3),
                "pixels"
            )

        if len(valid_old) < 3:
            print("Not enough validated tracks for camera estimation.")
            break

        # Estimate camera movement using validated tracks
        matrix, mask = cv2.estimateAffinePartial2D(
            valid_old,
            valid_new,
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
            valid_old.reshape(-1, 1, 2),
            matrix
        ).reshape(-1, 2)

        residuals = valid_new - predicted

        residual_magnitudes = np.linalg.norm(
            residuals,
            axis=1
        )

        camera_magnitudes = np.linalg.norm(
            predicted - valid_old,
            axis=1
        )

        inliers = mask.flatten() == 1
        outliers = ~inliers

        valid_cumulative += residual_magnitudes

        successful_pairs += 1

        print("RANSAC inliers:", int(np.sum(inliers)))
        print("RANSAC outliers:", int(np.sum(outliers)))

        print(
            "Average camera movement:",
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
            round(float(np.mean(valid_cumulative)), 2),
            "pixels"
        )

        # Save final pair information for visualization
        final_frame = current_frame.copy()
        final_inliers = valid_new[inliers].copy()
        final_outliers = valid_new[outliers].copy()
        final_rejected = rejected_points.copy()
        final_predictions = predicted.copy()
        final_valid_points = valid_new.copy()
        final_mask = inliers.copy()

        # Continue with surviving validated tracks
        points = valid_new
        track_ids = valid_ids
        cumulative_residual = valid_cumulative
        previous_gray = current_gray

    cap.release()

    print("\n========== VALIDATION SUMMARY ==========")

    print("Successful transitions:", successful_pairs)
    print("Total rejected track instances:", total_rejected)
    print("Remaining tracks:", len(points))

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

    # Generate final visualization
    if successful_pairs > 0:

        output = final_frame.copy()

        # Green: validated RANSAC inliers
        for point in final_inliers:
            x, y = np.round(point).astype(int)
            cv2.circle(output, (x, y), 3, (0, 255, 0), -1)

        # Orange: validated RANSAC outliers
        for point in final_outliers:
            x, y = np.round(point).astype(int)
            cv2.circle(output, (x, y), 5, (0, 165, 255), 2)

        # Magenta: forward-backward rejected points
        for point in final_rejected:
            x, y = np.round(point).astype(int)
            cv2.circle(output, (x, y), 5, (255, 0, 255), 2)

        # Red arrows: residual movement of validated points
        for predicted, actual in zip(
            final_predictions,
            final_valid_points
        ):
            px, py = np.round(predicted).astype(int)
            x, y = np.round(actual).astype(int)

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
            "forward_backward_tracking_validation.jpg"
        )

        if cv2.imwrite(output_path, output):
            print("\nVisualization saved:", output_path)
        else:
            print("\nERROR: Could not save visualization.")

    print("\nVISUALIZATION LEGEND:")
    print("Green = Validated RANSAC inliers")
    print("Orange = Validated RANSAC outliers")
    print("Magenta = Forward-backward rejected tracks")
    print("Red arrows = Residual movement")

    print("\nNOTE:")
    print("Forward-backward validation checks tracking consistency.")
    print("It does not guarantee that a track is correct.")
    print("Rejected tracks are not automatically moving objects.")
    print("Results are experimental, not proof of manipulation.")

    print("==========================================")


if __name__ == "__main__":
    main()

