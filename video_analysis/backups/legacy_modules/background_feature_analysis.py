
import cv2
import os

RATIO_THRESHOLD = 0.70
RANSAC_THRESHOLD = 5.0


def extract_frame(video_path, timestamp):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Cannot open video:", video_path)
        return None

    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)

    success, frame = cap.read()
    cap.release()

    if not success:
        print("ERROR: Cannot read frame.")
        return None

    return frame


def analyze_frames(frame1, frame2):

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=2000)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    matches = matcher.knnMatch(des1, des2, k=2)

    good_matches = []

    for pair in matches:

        if len(pair) == 2:

            m, n = pair

            if m.distance < RATIO_THRESHOLD * n.distance:
                good_matches.append(m)

    inliers = 0
    mask = None

    if len(good_matches) >= 4:

        import numpy as np

        points1 = []
        points2 = []

        for match in good_matches:

            points1.append(kp1[match.queryIdx].pt)
            points2.append(kp2[match.trainIdx].pt)

        points1 = np.float32(points1).reshape(-1, 1, 2)
        points2 = np.float32(points2).reshape(-1, 1, 2)

        matrix, mask = cv2.findHomography(
            points1,
            points2,
            cv2.RANSAC,
            RANSAC_THRESHOLD
        )

        if mask is not None:
            inliers = int(mask.sum())

    return kp1, kp2, good_matches, inliers, mask


def main():

    print("TRUSTVAULT BACKGROUND FEATURE ANALYSIS")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    time1 = float(input("Enter first video timestamp: "))
    time2 = float(input("Enter second video timestamp: "))

    frame1 = extract_frame(video1, time1)
    frame2 = extract_frame(video2, time2)

    if frame1 is None or frame2 is None:
        return

    result = analyze_frames(frame1, frame2)

    if result is None:
        print("Not enough visual features to compare.")
        return

    kp1, kp2, good_matches, inliers, mask = result

    print("\n========== BACKGROUND FEATURE RESULTS ==========")

    print("Video 1 keypoints:", len(kp1))
    print("Video 2 keypoints:", len(kp2))
    print("Good matches:", len(good_matches))
    print("RANSAC inliers:", inliers)
    print("RANSAC outliers:", len(good_matches) - inliers)

    if mask is not None:

        output = cv2.drawMatches(
            frame1,
            kp1,
            frame2,
            kp2,
            good_matches,
            None,
            matchesMask=mask.ravel().tolist(),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

    else:

        output = cv2.drawMatches(
            frame1,
            kp1,
            frame2,
            kp2,
            good_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

    output_path = os.path.join(
        "video_analysis",
        "background_feature_matches.jpg"
    )

    cv2.imwrite(output_path, output)

    print("\nVisualization saved:", os.path.abspath(output_path))

    print("\nNOTE:")
    print("This compares general visual features.")
    print("It does not isolate background objects.")
    print("It does not establish event identity or authenticity.")

    print("================================================")


if __name__ == "__main__":
    main()

