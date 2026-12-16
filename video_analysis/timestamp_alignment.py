
import os
import cv2
import numpy as np


def extract_video_features(video_path, interval=2):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video: " + video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS.")

    duration = total_frames / fps

    sift = cv2.SIFT_create(nfeatures=1000)

    extracted_frames = []

    timestamp = 0

    while timestamp < duration:

        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)

        success, frame = cap.read()

        if success:

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            keypoints, descriptors = sift.detectAndCompute(
                gray,
                None
            )

            extracted_frames.append({
                "timestamp": timestamp,
                "keypoints": keypoints,
                "descriptors": descriptors
            })

        timestamp += interval

    cap.release()

    return extracted_frames, duration


def compare_frames(frame1, frame2, matcher):

    descriptors1 = frame1["descriptors"]
    descriptors2 = frame2["descriptors"]

    if descriptors1 is None or descriptors2 is None:
        return 0, 0

    matches = matcher.knnMatch(
        descriptors1,
        descriptors2,
        k=2
    )

    good_matches = []

    for pair in matches:

        if len(pair) == 2:

            first, second = pair

            if first.distance < 0.70 * second.distance:
                good_matches.append(first)

    if len(good_matches) < 4:
        return len(good_matches), 0

    points1 = np.float32([
        frame1["keypoints"][m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    points2 = np.float32([
        frame2["keypoints"][m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        points1,
        points2,
        cv2.RANSAC,
        5.0
    )

    if homography is None or mask is None:
        return len(good_matches), 0

    inliers = int(mask.ravel().sum())

    return len(good_matches), inliers


def find_timestamp_alignment(video1, video2, interval=2):

    if not os.path.exists(video1):
        print("ERROR: First video not found.")
        return

    if not os.path.exists(video2):
        print("ERROR: Second video not found.")
        return

    try:

        frames1, duration1 = extract_video_features(
            video1, interval
        )

        frames2, duration2 = extract_video_features(
            video2, interval
        )

        print("\n========== TIMESTAMP ALIGNMENT ==========")

        print("Video 1 duration:", round(duration1, 2))
        print("Video 2 duration:", round(duration2, 2))

        print("Video 1 sampled frames:", len(frames1))
        print("Video 2 sampled frames:", len(frames2))

        matcher = cv2.BFMatcher(cv2.NORM_L2)

        results = []

        # Compare every sampled frame from Video 1
        # against every sampled frame from Video 2.

        for frame1 in frames1:

            for frame2 in frames2:

                good_matches, inliers = compare_frames(
                    frame1,
                    frame2,
                    matcher
                )

                results.append({
                    "timestamp1": frame1["timestamp"],
                    "timestamp2": frame2["timestamp"],
                    "good_matches": good_matches,
                    "ransac_inliers": inliers
                })

        # Sort candidate pairs by RANSAC inliers.
        results.sort(
            key=lambda item: (
                item["ransac_inliers"],
                item["good_matches"]
            ),
            reverse=True
        )

        print("\nTOP CANDIDATE TIMESTAMP PAIRS")

        for result in results[:10]:

            print("\nVideo 1 timestamp:",
                  result["timestamp1"], "seconds")

            print("Video 2 timestamp:",
                  result["timestamp2"], "seconds")

            print("Good matches:",
                  result["good_matches"])

            print("RANSAC inliers:",
                  result["ransac_inliers"])

        print("\n=========================================")

        print("Total frame-pair comparisons:", len(results))

        print(
            "NOTE: These are candidate visual correspondences, "
            "not proof of the same event or video authenticity."
        )

    except Exception as error:

        print("ERROR:", error)


if __name__ == "__main__":

    print("========== TRUSTVAULT TIMESTAMP ALIGNMENT ==========")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    find_timestamp_alignment(
        video1,
        video2,
        interval=2
    )
