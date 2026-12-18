
import os
import csv
import cv2
import numpy as np
from datetime import datetime


MINIMUM_TRACKED_POINTS = 8
MINIMUM_INLIERS = 6
MAXIMUM_FEATURES = 500
RANSAC_THRESHOLD = 3.0


def calculate_stats(values, label):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        print(label + ": No valid values.")
        return

    print(
        label + " average:",
        round(float(np.mean(values)), 2)
    )

    print(
        label + " maximum:",
        round(float(np.max(values)), 2)
    )


def read_frame_at(cap, timestamp, fps):

    frame_number = int(round(timestamp * fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    if not success or frame is None:
        return None

    return frame


def estimate_camera_motion(frame1, frame2):

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    points1 = cv2.goodFeaturesToTrack(
        gray1,
        maxCorners=MAXIMUM_FEATURES,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7
    )

    if points1 is None or len(points1) < MINIMUM_TRACKED_POINTS:
        return {
            "status": "FAILED",
            "reason": "Not enough features detected."
        }

    points2, status, error = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        points1,
        None
    )

    if points2 is None or status is None:
        return {
            "status": "FAILED",
            "reason": "Feature tracking failed."
        }

    valid = status.flatten() == 1

    good_old = points1[valid].reshape(-1, 2)
    good_new = points2[valid].reshape(-1, 2)

    tracked_count = len(good_old)

    if tracked_count < MINIMUM_TRACKED_POINTS:
        return {
            "status": "FAILED",
            "reason": "Too few successfully tracked points.",
            "tracked": tracked_count
        }

    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        good_old,
        good_new,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD
    )

    if matrix is None or inlier_mask is None:
        return {
            "status": "FAILED",
            "reason": "Camera transformation could not be estimated.",
            "tracked": tracked_count
        }

    if not np.all(np.isfinite(matrix)):
        return {
            "status": "FAILED",
            "reason": "Invalid transformation matrix.",
            "tracked": tracked_count
        }

    inliers = inlier_mask.flatten() == 1
    outliers = ~inliers

    inlier_count = int(np.sum(inliers))
    inlier_ratio = inlier_count / tracked_count

    if inlier_count < MINIMUM_INLIERS:
        return {
            "status": "FAILED",
            "reason": "Too few RANSAC inliers.",
            "tracked": tracked_count,
            "inliers": inlier_count,
            "inlier_ratio": inlier_ratio
        }

    predicted_points = cv2.transform(
        good_old.reshape(-1, 1, 2),
        matrix
    ).reshape(-1, 2)

    residuals = good_new - predicted_points

    residual_displacements = np.linalg.norm(
        residuals,
        axis=1
    )

    camera_displacements = np.linalg.norm(
        predicted_points - good_old,
        axis=1
    )

    translation_x = float(matrix[0, 2])
    translation_y = float(matrix[1, 2])

    rotation = float(
        np.degrees(
            np.arctan2(matrix[1, 0], matrix[0, 0])
        )
    )

    scale = float(
        np.sqrt(
            matrix[0, 0] ** 2 + matrix[1, 0] ** 2
        )
    )

    return {
        "status": "SUCCESS",
        "matrix": matrix,
        "old_points": good_old,
        "new_points": good_new,
        "predicted_points": predicted_points,
        "inliers": inliers,
        "outliers": outliers,
        "tracked": tracked_count,
        "inlier_count": inlier_count,
        "outlier_count": int(np.sum(outliers)),
        "inlier_ratio": inlier_ratio,
        "camera_displacements": camera_displacements,
        "residual_displacements": residual_displacements,
        "translation_x": translation_x,
        "translation_y": translation_y,
        "rotation": rotation,
        "scale": scale
    }


def create_visualization(frame, result, output_path):

    output = frame.copy()

    for old, new, predicted, is_inlier in zip(
        result["old_points"],
        result["new_points"],
        result["predicted_points"],
        result["inliers"]
    ):

        x, y = np.round(new).astype(int)
        px, py = np.round(predicted).astype(int)

        if is_inlier:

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

    return cv2.imwrite(output_path, output)


def print_result(result):

    if result["status"] != "SUCCESS":
        print("ANALYSIS FAILED:", result.get("reason", "Unknown error."))
        return

    print("\n---------- CAMERA MOVEMENT ----------")

    print(
        "Estimated horizontal translation:",
        round(result["translation_x"], 2),
        "pixels"
    )

    print(
        "Estimated vertical translation:",
        round(result["translation_y"], 2),
        "pixels"
    )

    print(
        "Estimated rotation:",
        round(result["rotation"], 2),
        "degrees"
    )

    print(
        "Estimated scale:",
        round(result["scale"], 4)
    )

    print("\n---------- TRACKING QUALITY ----------")

    print("Tracked points:", result["tracked"])
    print("RANSAC inliers:", result["inlier_count"])
    print("RANSAC outliers:", result["outlier_count"])

    print(
        "Inlier ratio:",
        round(result["inlier_ratio"], 3)
    )

    print("\n---------- RESIDUAL MOVEMENT ----------")

    calculate_stats(
        result["residual_displacements"][result["inliers"]],
        "Inlier residual movement"
    )

    calculate_stats(
        result["residual_displacements"][result["outliers"]],
        "Outlier residual movement"
    )


def run_single_timestamp(cap, fps, output_folder):

    try:
        timestamp = float(
            input("Enter timestamp in seconds: ")
        )
    except ValueError:
        print("ERROR: Enter a valid timestamp.")
        return

    if timestamp < 0:
        print("ERROR: Timestamp cannot be negative.")
        return

    frame1 = read_frame_at(cap, timestamp, fps)
    frame2 = read_frame_at(cap, timestamp + (1 / fps), fps)

    if frame1 is None or frame2 is None:
        print("ERROR: Could not read the requested frames.")
        return

    result = estimate_camera_motion(frame1, frame2)

    print_result(result)

    if result["status"] == "SUCCESS":

        output_path = os.path.join(
            output_folder,
            "camera_motion_single.jpg"
        )

        if create_visualization(frame2, result, output_path):
            print("\nVisualization saved:", output_path)
        else:
            print("\nERROR: Could not save visualization.")


def run_sequence(cap, fps, duration_seconds, output_folder):

    try:
        start_time = float(
            input("Enter starting timestamp in seconds: ")
        )

        duration = float(
            input("Enter analysis duration in seconds: ")
        )

        interval = float(
            input("Enter sampling interval in seconds (example 2): ")
        )

    except ValueError:
        print("ERROR: Enter valid numeric values.")
        return

    if start_time < 0 or duration <= 0 or interval <= 0:
        print("ERROR: Invalid time settings.")
        return

    if start_time + duration > duration_seconds:
        print("ERROR: Requested analysis exceeds video duration.")
        return

    timestamps = np.arange(
        start_time,
        start_time + duration,
        interval
    )

    if len(timestamps) < 2:
        print("ERROR: At least two sampled frames are required.")
        return

    results = []
    failed_count = 0

    print("\n========== SEQUENCE ANALYSIS ==========")
    print("Sampled frames:", len(timestamps))
    print("Sampling interval:", interval, "seconds")

    for index in range(len(timestamps) - 1):

        time1 = float(timestamps[index])
        time2 = float(timestamps[index + 1])

        frame1 = read_frame_at(cap, time1, fps)
        frame2 = read_frame_at(cap, time2, fps)

        print(
            "\nComparing:",
            round(time1, 2),
            "seconds ->",
            round(time2, 2),
            "seconds"
        )

        if frame1 is None or frame2 is None:
            print("FAILED: Could not read frames.")
            failed_count += 1
            continue

        result = estimate_camera_motion(frame1, frame2)

        if result["status"] != "SUCCESS":

            print(
                "FAILED:",
                result.get("reason", "Unknown error.")
            )

            failed_count += 1
            continue

        result["start_time"] = time1
        result["end_time"] = time2

        results.append(result)

        print(
            "Inliers:",
            result["inlier_count"],
            "| Inlier ratio:",
            round(result["inlier_ratio"], 3),
            "| Rotation:",
            round(result["rotation"], 2),
            "degrees"
        )

        image_name = "sequence_" + str(index + 1).zfill(3) + ".jpg"

        image_path = os.path.join(
            output_folder,
            image_name
        )

        if not create_visualization(frame2, result, image_path):
            print("WARNING: Could not save visualization.")

    print("\n========== SEQUENCE SUMMARY ==========")

    print("Successful comparisons:", len(results))
    print("Failed comparisons:", failed_count)

    if not results:
        print("No reliable camera transformations were estimated.")
        return

    calculate_stats(
        [r["translation_x"] for r in results],
        "Horizontal camera translation"
    )

    calculate_stats(
        [r["translation_y"] for r in results],
        "Vertical camera translation"
    )

    calculate_stats(
        [r["rotation"] for r in results],
        "Camera rotation"
    )

    calculate_stats(
        [r["scale"] for r in results],
        "Estimated camera scale"
    )

    calculate_stats(
        [r["inlier_ratio"] for r in results],
        "RANSAC inlier ratio"
    )

    calculate_stats(
        [
            np.mean(r["residual_displacements"][r["inliers"]])
            for r in results
        ],
        "Average inlier residual movement"
    )

    csv_path = os.path.join(
        output_folder,
        "camera_motion_sequence_summary.csv"
    )

    try:

        with open(csv_path, "w", newline="", encoding="utf-8") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Start Time",
                "End Time",
                "Tracked Points",
                "Inliers",
                "Outliers",
                "Inlier Ratio",
                "Translation X",
                "Translation Y",
                "Rotation Degrees",
                "Scale",
                "Average Inlier Residual",
                "Average Outlier Residual"
            ])

            for result in results:

                inlier_residuals = result["residual_displacements"][
                    result["inliers"]
                ]

                outlier_residuals = result["residual_displacements"][
                    result["outliers"]
                ]

                writer.writerow([
                    result["start_time"],
                    result["end_time"],
                    result["tracked"],
                    result["inlier_count"],
                    result["outlier_count"],
                    result["inlier_ratio"],
                    result["translation_x"],
                    result["translation_y"],
                    result["rotation"],
                    result["scale"],
                    float(np.mean(inlier_residuals)),
                    (
                        float(np.mean(outlier_residuals))
                        if len(outlier_residuals) > 0
                        else ""
                    )
                ])

        print("\nCSV summary saved:", csv_path)

    except OSError as error:
        print("\nERROR: Could not save CSV:", error)

    print("\nVisualizations saved in:", output_folder)


def main():

    print("========== TRUSTVAULT CAMERA MOTION ANALYSIS ==========")

    video_path = input("Enter video path: ").strip().strip('"')

    if not os.path.isfile(video_path):
        print("ERROR: Video file not found.")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        print("ERROR: Invalid video information.")
        cap.release()
        return

    duration_seconds = total_frames / fps

    print("\nVideo duration:", round(duration_seconds, 2), "seconds")
    print("Video FPS:", round(fps, 2))

    print("\nSelect analysis mode:")
    print("1. Single timestamp analysis")
    print("2. Multi-frame sequence analysis")

    mode = input("Enter choice (1 or 2): ").strip()

    output_folder = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "camera_motion_results_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    os.makedirs(output_folder, exist_ok=True)

    if mode == "1":

        run_single_timestamp(
            cap,
            fps,
            output_folder
        )

    elif mode == "2":

        run_sequence(
            cap,
            fps,
            duration_seconds,
            output_folder
        )

    else:
        print("ERROR: Invalid choice.")

    cap.release()

    print("\nNOTE:")
    print("RANSAC inliers represent points consistent with the estimated")
    print("dominant transformation. Outliers are not automatically objects.")
    print("Lighting changes and camera movement can affect tracking.")
    print("This affine model is an estimate, not perfect camera compensation.")
    print("These results do not prove shared activity or video authenticity.")

    print("\n========================================================")


if __name__ == "__main__":
    main()
