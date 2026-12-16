
import os
import cv2
import numpy as np


def visualize_video_matches(video1_path, video2_path, timestamp_seconds=5):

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

        cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)

        success1, frame1 = cap1.read()
        success2, frame2 = cap2.read()

        if not success1 or not success2:
            print("ERROR: Could not read video frames.")
            return

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=1000)

        keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)

        if descriptors1 is None or descriptors2 is None:
            print("Not enough features to visualize.")
            return

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        matches = matcher.knnMatch(
            descriptors1,
            descriptors2,
            k=2
        )

        good_matches = []

        for pair in matches:
            if len(pair) == 2:
                first, second = pair

                if first.distance < 0.75 * second.distance:
                    good_matches.append(first)

        print("\n========== MATCH VISUALIZATION ==========")
        print("Video 1 keypoints:", len(keypoints1))
        print("Video 2 keypoints:", len(keypoints2))
        print("Good matches:", len(good_matches))

        # Draw all good ORB matches.
        output = cv2.drawMatches(
            frame1,
            keypoints1,
            frame2,
            keypoints2,
            good_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "orb_matches.jpg"
        )

        saved = cv2.imwrite(output_path, output)

        if saved:
            print("\nVisualization saved successfully.")
            print("Image path:", output_path)
        else:
            print("\nERROR: Could not save visualization.")

        # Try RANSAC if enough matches are available.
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

                print("RANSAC inliers:", len(inlier_matches))
                print("RANSAC outliers:", len(good_matches) - len(inlier_matches))
            else:
                print("RANSAC could not estimate a transformation.")

        else:
            print("Not enough matches for RANSAC.")

        print("=========================================")

    finally:
        cap1.release()
        cap2.release()


if __name__ == "__main__":

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    visualize_video_matches(video1, video2)

