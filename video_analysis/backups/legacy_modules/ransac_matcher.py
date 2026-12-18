
import os
import cv2


def match_video_with_ransac(video1_path, video2_path, timestamp_seconds=5):

    if not os.path.exists(video1_path):
        return {"status": "ERROR", "message": "First video not found."}

    if not os.path.exists(video2_path):
        return {"status": "ERROR", "message": "Second video not found."}

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    try:
        if not cap1.isOpened() or not cap2.isOpened():
            return {"status": "ERROR", "message": "Could not open videos."}

        # Move both videos to the selected timestamp.
        cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)

        success1, frame1 = cap1.read()
        success2, frame2 = cap2.read()

        if not success1 or not success2:
            return {
                "status": "ERROR",
                "message": "Could not read frames at selected timestamp."
            }

        # Convert frames to grayscale.
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Detect ORB features.
        orb = cv2.ORB_create(nfeatures=1000)

        keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)

        if descriptors1 is None or descriptors2 is None:
            return {
                "status": "SUCCESS",
                "message": "Not enough visual features.",
                "keypoints_video1": len(keypoints1),
                "keypoints_video2": len(keypoints2),
                "good_matches": 0,
                "ransac_inliers": 0,
                "ransac_outliers": 0
            }

        # Match ORB descriptors.
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        matches = matcher.knnMatch(
            descriptors1,
            descriptors2,
            k=2
        )

        # Apply ratio test.
        good_matches = []

        for pair in matches:
            if len(pair) == 2:
                first, second = pair

                if first.distance < 0.75 * second.distance:
                    good_matches.append(first)

        if len(good_matches) < 4:
            return {
                "status": "SUCCESS",
                "message": "Not enough good matches for RANSAC.",
                "keypoints_video1": len(keypoints1),
                "keypoints_video2": len(keypoints2),
                "good_matches": len(good_matches),
                "ransac_inliers": 0,
                "ransac_outliers": 0
            }

        # Get matching point coordinates.
        points1 = [
            keypoints1[m.queryIdx].pt
            for m in good_matches
        ]

        points2 = [
            keypoints2[m.trainIdx].pt
            for m in good_matches
        ]

        import numpy as np

        points1 = np.float32(points1).reshape(-1, 1, 2)
        points2 = np.float32(points2).reshape(-1, 1, 2)

        # Apply RANSAC homography estimation.
        homography, mask = cv2.findHomography(
            points1,
            points2,
            cv2.RANSAC,
            5.0
        )

        if homography is None or mask is None:
            return {
                "status": "SUCCESS",
                "message": "RANSAC could not estimate a reliable transformation.",
                "keypoints_video1": len(keypoints1),
                "keypoints_video2": len(keypoints2),
                "good_matches": len(good_matches),
                "ransac_inliers": 0,
                "ransac_outliers": len(good_matches)
            }

        inliers = int(mask.ravel().sum())
        outliers = len(good_matches) - inliers

        return {
            "status": "SUCCESS",
            "timestamp_seconds": timestamp_seconds,
            "keypoints_video1": len(keypoints1),
            "keypoints_video2": len(keypoints2),
            "good_matches": len(good_matches),
            "ransac_inliers": inliers,
            "ransac_outliers": outliers,
            "message": "RANSAC comparison completed. Results are visual indicators, not proof of authenticity."
        }

    finally:
        cap1.release()
        cap2.release()


if __name__ == "__main__":

    print("========== RANSAC FEATURE MATCHING ==========")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    result = match_video_with_ransac(video1, video2)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("=============================================")
