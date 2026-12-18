
import os
import cv2
import numpy as np


def compare_at_timestamp(cap1, cap2, sift, timestamp):

    cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)

    success1, frame1 = cap1.read()
    success2, frame2 = cap2.read()

    if not success1 or not success2:
        return None

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return {
            "timestamp": timestamp,
            "keypoints1": len(kp1),
            "keypoints2": len(kp2),
            "good_matches": 0,
            "inliers": 0,
            "outliers": 0,
            "message": "Not enough features"
        }

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    matches = matcher.knnMatch(des1, des2, k=2)

    good_matches = []

    for pair in matches:
        if len(pair) == 2:
            first, second = pair

            if first.distance < 0.70 * second.distance:
                good_matches.append(first)

    inliers = 0
    outliers = 0
    message = "Comparison completed"

    if len(good_matches) >= 4:

        points1 = np.float32([
            kp1[m.queryIdx].pt for m in good_matches
        ]).reshape(-1, 1, 2)

        points2 = np.float32([
            kp2[m.trainIdx].pt for m in good_matches
        ]).reshape(-1, 1, 2)

        homography, mask = cv2.findHomography(
            points1,
            points2,
            cv2.RANSAC,
            5.0
        )

        if homography is not None and mask is not None:
            inliers = int(mask.ravel().sum())
            outliers = len(good_matches) - inliers
        else:
            outliers = len(good_matches)
            message = "RANSAC could not estimate transformation"

    else:
        message = "Not enough matches for RANSAC"

    return {
        "timestamp": timestamp,
        "keypoints1": len(kp1),
        "keypoints2": len(kp2),
        "good_matches": len(good_matches),
        "inliers": inliers,
        "outliers": outliers,
        "message": message
    }


def compare_videos(video1_path, video2_path, interval=5):

    if not os.path.exists(video1_path):
        print("ERROR: First video not found.")
        return

    if not os.path.exists(video2_path):
        print("ERROR: Second video not found.")
        return

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    try:
        if not cap1.isOpened() or not cap2.isOpened():
            print("ERROR: Could not open videos.")
            return

        fps1 = cap1.get(cv2.CAP_PROP_FPS)
        fps2 = cap2.get(cv2.CAP_PROP_FPS)

        frames1 = cap1.get(cv2.CAP_PROP_FRAME_COUNT)
        frames2 = cap2.get(cv2.CAP_PROP_FRAME_COUNT)

        if fps1 <= 0 or fps2 <= 0:
            print("ERROR: Invalid video FPS.")
            return

        duration1 = frames1 / fps1
        duration2 = frames2 / fps2

        common_duration = min(duration1, duration2)

        sift = cv2.SIFT_create(nfeatures=1500)

        print("\n========== MULTI-TIMESTAMP SIFT ==========")
        print("Video 1 duration:", round(duration1, 2), "seconds")
        print("Video 2 duration:", round(duration2, 2), "seconds")
        print("Common duration:", round(common_duration, 2), "seconds")

        timestamp = 0
        successful_comparisons = 0

        while timestamp < common_duration:

            result = compare_at_timestamp(
                cap1,
                cap2,
                sift,
                timestamp
            )

            if result is not None:
                successful_comparisons += 1

                print("\nTimestamp:", result["timestamp"], "seconds")
                print("Keypoints Video 1:", result["keypoints1"])
                print("Keypoints Video 2:", result["keypoints2"])
                print("Good matches:", result["good_matches"])
                print("RANSAC inliers:", result["inliers"])
                print("RANSAC outliers:", result["outliers"])
                print("Message:", result["message"])

            timestamp += interval

        print("\n==========================================")
        print("Successful frame comparisons:", successful_comparisons)
        print("NOTE: Matching results are visual indicators,")
        print("not proof of video authenticity.")

    finally:
        cap1.release()
        cap2.release()


if __name__ == "__main__":

    print("========== TRUSTVAULT VIDEO COMPARISON ==========")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    compare_videos(video1, video2, interval=5)

