
import os
import cv2


def match_video_features(
    video1_path,
    video2_path,
    timestamp_seconds=5
):

    if not os.path.exists(video1_path):
        return {
            "status": "ERROR",
            "message": "First video not found."
        }

    if not os.path.exists(video2_path):
        return {
            "status": "ERROR",
            "message": "Second video not found."
        }

    video1 = cv2.VideoCapture(video1_path)
    video2 = cv2.VideoCapture(video2_path)

    if not video1.isOpened() or not video2.isOpened():

        video1.release()
        video2.release()

        return {
            "status": "ERROR",
            "message": "Unable to open videos."
        }

    try:

        fps1 = video1.get(cv2.CAP_PROP_FPS)
        fps2 = video2.get(cv2.CAP_PROP_FPS)

        if fps1 <= 0 or fps2 <= 0 or timestamp_seconds < 0:
            return {
                "status": "ERROR",
                "message": "Invalid FPS or timestamp."
            }

        # Select frames at the requested timestamp
        video1.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp_seconds * 1000
        )

        video2.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp_seconds * 1000
        )

        success1, frame1 = video1.read()
        success2, frame2 = video2.read()

        if not success1 or not success2:
            return {
                "status": "ERROR",
                "message": "Could not read selected frames."
            }

        # Convert frames to grayscale
        gray1 = cv2.cvtColor(
            frame1,
            cv2.COLOR_BGR2GRAY
        )

        gray2 = cv2.cvtColor(
            frame2,
            cv2.COLOR_BGR2GRAY
        )

        # Create ORB detector
        orb = cv2.ORB_create(
            nfeatures=1000
        )

        # Detect keypoints and descriptors
        keypoints1, descriptors1 = orb.detectAndCompute(
            gray1,
            None
        )

        keypoints2, descriptors2 = orb.detectAndCompute(
            gray2,
            None
        )

        if descriptors1 is None or descriptors2 is None:

            return {
                "status": "SUCCESS",
                "message": "Not enough visual features detected.",
                "video1_keypoints": len(keypoints1),
                "video2_keypoints": len(keypoints2),
                "good_matches": 0
            }

        # Match descriptors using Hamming distance
        matcher = cv2.BFMatcher(
            cv2.NORM_HAMMING
        )

        matches = matcher.knnMatch(
            descriptors1,
            descriptors2,
            k=2
        )

        # Apply ratio test to filter weak matches
        good_matches = []

        for pair in matches:

            if len(pair) == 2:

                first, second = pair

                if first.distance < 0.75 * second.distance:

                    good_matches.append(first)

        return {

            "status": "SUCCESS",

            "timestamp_seconds": timestamp_seconds,

            "video1_keypoints": len(keypoints1),

            "video2_keypoints": len(keypoints2),

            "total_matches": len(matches),

            "good_matches": len(good_matches),

            "message": (
                "Feature matching completed. "
                "Match count alone does not prove authenticity."
            )

        }

    finally:

        video1.release()
        video2.release()


# =====================================
# TEST MODULE
# =====================================

if __name__ == "__main__":

    video1 = input(
        "Enter first video path: "
    ).strip().strip('"')

    video2 = input(
        "Enter second video path: "
    ).strip().strip('"')

    result = match_video_features(
        video1,
        video2,
        timestamp_seconds=5
    )

    print("\n========== ORB FEATURE MATCHING ==========")

    for key, value in result.items():

        print(f"{key}: {value}")

    print("\n==========================================")
