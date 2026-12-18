
import cv2
import os
import numpy as np


def extract_frames(video_path, timestamp):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Cannot open video.")
        return None, None

    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)

    success1, frame1 = cap.read()

    if not success1:
        cap.release()
        return None, None

    success2, frame2 = cap.read()

    cap.release()

    if not success2:
        return None, None

    return frame1, frame2


def track_features(frame1, frame2):

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    points = cv2.goodFeaturesToTrack(
        gray1,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7
    )

    if points is None:
        print("No features detected.")
        return None

    next_points, status, errors = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        points,
        None
    )

    if next_points is None or status is None:
        print("Optical flow tracking failed.")
        return None

    good_old = points[status.flatten() == 1]
    good_new = next_points[status.flatten() == 1]

    return good_old, good_new, errors


def main():

    print("TRUSTVAULT MOTION FEATURE TRACKING")

    video_path = input("Enter video path: ").strip().strip('"')

    timestamp = float(
        input("Enter starting timestamp in seconds: ")
    )

    frame1, frame2 = extract_frames(
        video_path,
        timestamp
    )

    if frame1 is None or frame2 is None:
        print("Could not extract consecutive frames.")
        return

    result = track_features(frame1, frame2)

    if result is None:
        return

    good_old, good_new, errors = result

    print("\n========== TRACKING RESULTS ==========")

    print("Detected and tracked features:", len(good_old))

    if len(good_old) > 0:

        movements = np.linalg.norm(
            good_new - good_old,
            axis=1
        )

        print(
            "Average image displacement:",
            round(float(np.mean(movements)), 2),
            "pixels"
        )

        print(
            "Maximum image displacement:",
            round(float(np.max(movements)), 2),
            "pixels"
        )

        print(
            "Minimum image displacement:",
            round(float(np.min(movements)), 2),
            "pixels"
        )

    output = frame2.copy()

    for old, new in zip(good_old, good_new):

        x1, y1 = old.ravel().astype(int)
        x2, y2 = new.ravel().astype(int)

        cv2.circle(
            output,
            (x2, y2),
            4,
            (0, 255, 0),
            -1
        )

        cv2.line(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            1
        )

    output_path = os.path.join(
        "video_analysis",
        "motion_feature_tracking.jpg"
    )

    cv2.imwrite(output_path, output)

    print("\nVisualization saved:", os.path.abspath(output_path))

    print("\nNOTE:")
    print("Image displacement includes camera movement.")
    print("It does not directly identify moving objects.")
    print("Camera motion compensation is needed for that.")

    print("======================================")


if __name__ == "__main__":
    main()
