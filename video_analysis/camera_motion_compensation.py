
import cv2
import numpy as np
import os


def calculate_stats(values, label):

    if len(values) == 0:
        print(label + ": No points available.")
        return

    print(
        label + " average:",
        round(float(np.mean(values)), 2),
        "pixels"
    )

    print(
        label + " maximum:",
        round(float(np.max(values)), 2),
        "pixels"
    )


def main():

    print("TRUSTVAULT CAMERA MOTION COMPENSATION")

    video_path = input("Enter video path: ").strip().strip('"')

    if not os.path.exists(video_path):
        print("ERROR: Video file not found.")
        return

    try:
        start_time = float(
            input("Enter starting timestamp in seconds: ")
        )
    except ValueError:
        print("ERROR: Enter a valid timestamp.")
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

    if start_frame + 1 >= total_frames:
        print("ERROR: Invalid starting timestamp.")
        cap.release()
        return

    # Read two consecutive frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    success1, frame1 = cap.read()
    success2, frame2 = cap.read()

    cap.release()

    if not success1 or not success2:
        print("ERROR: Could not read video frames.")
        return

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # Detect features
    points1 = cv2.goodFeaturesToTrack(
        gray1,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7
    )

    if points1 is None or len(points1) < 3:
        print("ERROR: Not enough features detected.")
        return

    # Track features
    points2, status, error = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        points1,
        None
    )

    if points2 is None or status is None:
        print("ERROR: Feature tracking failed.")
        return

    # Keep successfully tracked points
    good_old = points1[status.flatten() == 1]
    good_new = points2[status.flatten() == 1]

    # Convert to consistent shape (N, 2)
    good_old = good_old.reshape(-1, 2)
    good_new = good_new.reshape(-1, 2)

    print("\n========== COMPENSATION RESULTS ==========")

    print("Detected features:", len(points1))
    print("Successfully tracked features:", len(good_new))

    if len(good_old) < 3:
        print("ERROR: Not enough tracked features.")
        return

    # Estimate camera transformation using RANSAC
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        good_old,
        good_new,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0
    )

    if matrix is None or inlier_mask is None:
        print("ERROR: Could not estimate camera movement.")
        return

    if not np.all(np.isfinite(matrix)):
        print("ERROR: Invalid transformation matrix.")
        return

    # Identify inliers and outliers
    inliers = inlier_mask.flatten() == 1
    outliers = ~inliers

    print("RANSAC inliers:", int(np.sum(inliers)))
    print("RANSAC outliers:", int(np.sum(outliers)))

    # Apply estimated camera transformation to ALL points
    predicted_points = cv2.transform(
        good_old.reshape(-1, 1, 2),
        matrix
    ).reshape(-1, 2)

    # Calculate residual movement for ALL points
    residuals = good_new - predicted_points

    residual_displacements = np.linalg.norm(
        residuals,
        axis=1
    )

    # Calculate estimated camera displacement
    camera_displacements = np.linalg.norm(
        predicted_points - good_old,
        axis=1
    )

    print("\n---------- ALL TRACKED POINTS ----------")

    calculate_stats(
        camera_displacements,
        "Estimated camera displacement"
    )

    calculate_stats(
        residual_displacements,
        "Residual movement"
    )

    # Separate residual values
    inlier_residuals = residual_displacements[inliers]
    outlier_residuals = residual_displacements[outliers]

    print("\n---------- INLIER ANALYSIS ----------")

    calculate_stats(
        inlier_residuals,
        "Inlier residual movement"
    )

    print("\n---------- OUTLIER ANALYSIS ----------")

    calculate_stats(
        outlier_residuals,
        "Outlier residual movement"
    )

    # Create visualization
    output = frame2.copy()

    for old, new, predicted, is_inlier in zip(
        good_old,
        good_new,
        predicted_points,
        inliers
    ):

        x, y = np.round(new).astype(int)
        px, py = np.round(predicted).astype(int)

        if is_inlier:

            # Green: RANSAC inlier
            # Red arrow: residual movement
            cv2.circle(
                output,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

            cv2.arrowedLine(
                output,
                (px, py),
                (x, y),
                (0, 0, 255),
                2,
                tipLength=0.3
            )

        else:

            # Orange: RANSAC outlier
            # Blue arrow: residual movement
            cv2.circle(
                output,
                (x, y),
                5,
                (0, 165, 255),
                2
            )

            cv2.arrowedLine(
                output,
                (px, py),
                (x, y),
                (255, 0, 0),
                2,
                tipLength=0.3
            )

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "camera_motion_compensation.jpg"
    )

    if cv2.imwrite(output_path, output):
        print("\nVisualization saved:", output_path)
    else:
        print("\nERROR: Could not save visualization.")

    print("\nVISUALIZATION LEGEND:")
    print("Green circles = RANSAC inliers")
    print("Orange circles = RANSAC outliers")
    print("Red arrows = Inlier residual movement")
    print("Blue arrows = Outlier residual movement")

    print("\nNOTE:")
    print("Outliers are not automatically moving objects.")
    print("Inliers can also include moving objects.")
    print("Results are experimental, not proof of manipulation.")

    print("==========================================")


if __name__ == "__main__":
    main()
