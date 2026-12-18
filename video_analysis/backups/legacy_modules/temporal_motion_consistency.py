
import cv2
import numpy as np
import os


def analyze_frame_pair(frame1, frame2):

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    points1 = cv2.goodFeaturesToTrack(
        gray1,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7
    )

    if points1 is None or len(points1) < 3:
        return None

    points2, status, error = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        points1,
        None
    )

    if points2 is None or status is None:
        return None

    good_old = points1[status.flatten() == 1].reshape(-1, 2)
    good_new = points2[status.flatten() == 1].reshape(-1, 2)

    if len(good_old) < 3:
        return None

    matrix, mask = cv2.estimateAffinePartial2D(
        good_old,
        good_new,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0
    )

    if matrix is None or mask is None:
        return None

    if not np.all(np.isfinite(matrix)):
        return None

    predicted = cv2.transform(
        good_old.reshape(-1, 1, 2),
        matrix
    ).reshape(-1, 2)

    residuals = np.linalg.norm(
        good_new - predicted,
        axis=1
    )

    inliers = mask.flatten() == 1
    outliers = ~inliers

    camera_motion = np.linalg.norm(
        predicted - good_old,
        axis=1
    )

    return {
        "tracked": len(good_new),
        "inliers": int(np.sum(inliers)),
        "outliers": int(np.sum(outliers)),
        "camera_motion": float(np.mean(camera_motion)),
        "all_residual": float(np.mean(residuals)),
        "inlier_residual": (
            float(np.mean(residuals[inliers]))
            if np.any(inliers) else None
        ),
        "outlier_residual": (
            float(np.mean(residuals[outliers]))
            if np.any(outliers) else None
        )
    }


def main():

    print("TRUSTVAULT TEMPORAL MOTION CONSISTENCY")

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

    results = []

    print("\nAnalyzing 5 consecutive frame pairs...")

    for i in range(5):

        success1, frame1 = cap.read()
        success2, frame2 = cap.read()

        if not success1 or not success2:
            print("Could not read pair:", i + 1)
            break

        result = analyze_frame_pair(frame1, frame2)

        if result is None:
            print("Pair", i + 1, ": Analysis failed.")
            continue

        result["pair"] = i + 1
        results.append(result)

        print("\n---------- FRAME PAIR", i + 1, "----------")

        print("Tracked features:", result["tracked"])
        print("RANSAC inliers:", result["inliers"])
        print("RANSAC outliers:", result["outliers"])

        print(
            "Estimated camera movement:",
            round(result["camera_motion"], 2),
            "pixels"
        )

        print(
            "Average residual movement:",
            round(result["all_residual"], 2),
            "pixels"
        )

        if result["inlier_residual"] is not None:
            print(
                "Inlier residual:",
                round(result["inlier_residual"], 2),
                "pixels"
            )

        if result["outlier_residual"] is not None:
            print(
                "Outlier residual:",
                round(result["outlier_residual"], 2),
                "pixels"
            )

    cap.release()

    print("\n========== TEMPORAL SUMMARY ==========")

    if not results:
        print("No successful frame-pair analyses.")
        return

    print("Successful comparisons:", len(results))

    print(
        "Average camera movement:",
        round(
            float(np.mean([r["camera_motion"] for r in results])),
            2
        ),
        "pixels"
    )

    print(
        "Average residual movement:",
        round(
            float(np.mean([r["all_residual"] for r in results])),
            2
        ),
        "pixels"
    )

    print(
        "Total RANSAC inliers:",
        sum(r["inliers"] for r in results)
    )

    print(
        "Total RANSAC outliers:",
        sum(r["outliers"] for r in results)
    )

    print("\nNOTE:")
    print("Each frame pair is analyzed independently.")
    print("The same physical feature may be counted repeatedly.")
    print("Outliers do not automatically indicate moving objects.")
    print("Results are experimental, not proof of manipulation.")

    print("======================================")


if __name__ == "__main__":
    main()
