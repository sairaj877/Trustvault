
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
        print("ERROR: Cannot read frame at", timestamp)
        return None

    return frame


def compare_frames(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=1500)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return len(kp1), len(kp2), 0, 0

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)

    good_matches = []

    for pair in pairs:
        if len(pair) == 2:
            m, n = pair

            if m.distance < RATIO_THRESHOLD * n.distance:
                good_matches.append(m)

    inliers = 0

    if len(good_matches) >= 4:
        points1 = []
        points2 = []

        for match in good_matches:
            points1.append(kp1[match.queryIdx].pt)
            points2.append(kp2[match.trainIdx].pt)

        import numpy as np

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

    return len(kp1), len(kp2), len(good_matches), inliers


def main():
    print("TRUSTVAULT SEQUENCE CONSISTENCY VERIFICATION")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    start1 = float(input("Enter first video starting timestamp: "))
    start2 = float(input("Enter second video starting timestamp: "))

    interval = 2
    number_of_samples = 5

    print("\n========== SEQUENCE RESULTS ==========")

    results = []

    for i in range(number_of_samples):
        time1 = start1 + i * interval
        time2 = start2 + i * interval

        frame1 = extract_frame(video1, time1)
        frame2 = extract_frame(video2, time2)

        if frame1 is None or frame2 is None:
            print("\nSkipping unavailable frame pair.")
            continue

        kp1, kp2, good, inliers = compare_frames(
            frame1,
            frame2
        )

        results.append(inliers)

        print("\nComparison", i + 1)
        print("Video 1 timestamp:", time1)
        print("Video 2 timestamp:", time2)
        print("Video 1 keypoints:", kp1)
        print("Video 2 keypoints:", kp2)
        print("Good matches:", good)
        print("RANSAC inliers:", inliers)

    print("\n========== SUMMARY ==========")
    print("Completed comparisons:", len(results))

    if results:
        print("Total RANSAC inliers:", sum(results))
        print("Average RANSAC inliers:", round(sum(results) / len(results), 2))
        print("Comparisons with at least one inlier:",
              sum(1 for value in results if value > 0))

    print("\nNOTE:")
    print("Repeated geometric matches across frames can support")
    print("a candidate visual alignment.")
    print("They do not prove authenticity or event identity.")
    print("======================================")


if __name__ == "__main__":
    main()

