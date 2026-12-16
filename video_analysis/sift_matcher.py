
import os
import cv2
import numpy as np


def match_videos_with_sift(video1_path, video2_path, timestamp_seconds=5):

    if not os.path.exists(video1_path):
        return {"status": "ERROR", "message": "First video not found."}

    if not os.path.exists(video2_path):
        return {"status": "ERROR", "message": "Second video not found."}

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    try:
        if not cap1.isOpened() or not cap2.isOpened():
            return {"status": "ERROR", "message": "Could not open videos."}

        cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)

        success1, frame1 = cap1.read()
        success2, frame2 = cap2.read()

        if not success1 or not success2:
            return {"status": "ERROR", "message": "Could not read frames."}

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Create SIFT detector.
        if not hasattr(cv2, "SIFT_create"):
            return {
                "status": "ERROR",
                "message": "SIFT is not available in this OpenCV installation."
            }

        sift = cv2.SIFT_create(nfeatures=1500)

        keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)

        if descriptors1 is None or descriptors2 is None:
            return {
                "status": "SUCCESS",
                "message": "Not enough features detected.",
                "keypoints_video1": len(keypoints1),
                "keypoints_video2": len(keypoints2),
                "good_matches": 0
            }

        # SIFT uses the L2 distance matcher.
        matcher = cv2.BFMatcher(cv2.NORM_L2)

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

                if first.distance < 0.70 * second.distance:
                    good_matches.append(first)

        result = {
            "status": "SUCCESS",
            "timestamp_seconds": timestamp_seconds,
            "keypoints_video1": len(keypoints1),
            "keypoints_video2": len(keypoints2),
            "good_matches": len(good_matches)
        }

        inlier_matches = []

        if len(good_matches) >= 4:

            points1 = np.float32([
                keypoints1[m.queryIdx].pt
                for m in good_matches
            ]).reshape(-1, 1, 2)

            points2 = np.float32([
                keypoints2[m.trainIdx].pt
                for m in good_matches
            ]).reshape(-1, 1, 2)

            homography, mask = cv2.findHomography(
                points1,
                points2,
                cv2.RANSAC,
                5.0
            )

            if homography is not None and mask is not None:

                inlier_matches = [
                    match
                    for match, is_inlier in zip(
                        good_matches, mask.ravel()
                    )
                    if is_inlier
                ]

                result["ransac_inliers"] = len(inlier_matches)
                result["ransac_outliers"] = (
                    len(good_matches) - len(inlier_matches)
                )

            else:
                result["ransac_inliers"] = 0
                result["ransac_outliers"] = len(good_matches)
                result["message"] = "RANSAC could not estimate transformation."

        else:
            result["ransac_inliers"] = 0
            result["ransac_outliers"] = 0
            result["message"] = "Not enough matches for RANSAC."

        # Draw the geometrically consistent matches.
        if inlier_matches:
            matches_to_draw = inlier_matches
        else:
            matches_to_draw = good_matches

        output = cv2.drawMatches(
            frame1,
            keypoints1,
            frame2,
            keypoints2,
            matches_to_draw,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "sift_matches.jpg"
        )

        if cv2.imwrite(output_path, output):
            result["visualization"] = output_path
        else:
            result["visualization"] = "Could not save image."

        result["message"] = result.get(
            "message",
            "SIFT matching completed. Results are visual indicators, not proof of authenticity."
        )

        return result

    finally:
        cap1.release()
        cap2.release()


if __name__ == "__main__":

    print("========== SIFT FEATURE MATCHING ==========")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    result = match_videos_with_sift(video1, video2)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("===========================================")

