
import cv2
import numpy as np
import os

RATIO_THRESHOLD = 0.70
RANSAC_THRESHOLD = 5.0

REGIONS = ["UPPER", "MIDDLE", "LOWER"]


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


def get_region(y, height):

    position = y / height

    if position < 0.35:
        return "UPPER"

    elif position < 0.65:
        return "MIDDLE"

    return "LOWER"


def compare_frames(frame1, frame2):

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=2000)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    pairs = matcher.knnMatch(des1, des2, k=2)

    good_matches = []

    for pair in pairs:

        if len(pair) == 2:

            m, n = pair

            if m.distance < RATIO_THRESHOLD * n.distance:
                good_matches.append(m)

    if len(good_matches) < 4:
        return {
            "good": len(good_matches),
            "inliers": 0,
            "regions1": {r: 0 for r in REGIONS},
            "regions2": {r: 0 for r in REGIONS}
        }

    points1 = np.float32([
        kp1[m.queryIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    points2 = np.float32([
        kp2[m.trainIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    matrix, mask = cv2.findHomography(
        points1,
        points2,
        cv2.RANSAC,
        RANSAC_THRESHOLD
    )

    regions1 = {r: 0 for r in REGIONS}
    regions2 = {r: 0 for r in REGIONS}

    if matrix is None or mask is None:
        return {
            "good": len(good_matches),
            "inliers": 0,
            "regions1": regions1,
            "regions2": regions2
        }

    inlier_matches = [
        match
        for match, is_inlier in zip(good_matches, mask.ravel())
        if is_inlier
    ]

    height1 = frame1.shape[0]
    height2 = frame2.shape[0]

    for match in inlier_matches:

        y1 = kp1[match.queryIdx].pt[1]
        y2 = kp2[match.trainIdx].pt[1]

        region1 = get_region(y1, height1)
        region2 = get_region(y2, height2)

        regions1[region1] += 1
        regions2[region2] += 1

    return {
        "good": len(good_matches),
        "inliers": len(inlier_matches),
        "regions1": regions1,
        "regions2": regions2
    }


def add_counts(total, current):

    for region in REGIONS:
        total[region] += current[region]


def print_distribution(title, counts):

    total = sum(counts.values())

    print("\n" + title)

    for region in REGIONS:

        count = counts[region]

        percentage = (
            count / total * 100
            if total > 0 else 0
        )

        print(
            region,
            ":",
            count,
            "matches (",
            round(percentage, 2),
            "% )"
        )

    print("Total:", total)


def main():

    print("TRUSTVAULT TEMPORAL REGION CONSISTENCY")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    start1 = float(input("Enter first video starting timestamp: "))
    start2 = float(input("Enter second video starting timestamp: "))

    interval = 2
    number_of_samples = 5

    total1 = {r: 0 for r in REGIONS}
    total2 = {r: 0 for r in REGIONS}

    completed = 0
    total_inliers = 0

    print("\n========== FRAME COMPARISONS ==========")

    for i in range(number_of_samples):

        time1 = start1 + i * interval
        time2 = start2 + i * interval

        frame1 = extract_frame(video1, time1)
        frame2 = extract_frame(video2, time2)

        if frame1 is None or frame2 is None:
            print("Skipping comparison", i + 1)
            continue

        result = compare_frames(frame1, frame2)

        if result is None:
            print("Not enough features in comparison", i + 1)
            continue

        print("\nComparison", i + 1)
        print("Video 1 timestamp:", time1)
        print("Video 2 timestamp:", time2)
        print("Good matches:", result["good"])
        print("RANSAC inliers:", result["inliers"])

        print("Video 1 regions:", result["regions1"])
        print("Video 2 regions:", result["regions2"])

        add_counts(total1, result["regions1"])
        add_counts(total2, result["regions2"])

        total_inliers += result["inliers"]
        completed += 1

    print("\n========== FINAL SUMMARY ==========")

    print("Completed comparisons:", completed)
    print("Total RANSAC inliers:", total_inliers)

    print_distribution(
        "VIDEO 1 TOTAL REGIONAL DISTRIBUTION",
        total1
    )

    print_distribution(
        "VIDEO 2 TOTAL REGIONAL DISTRIBUTION",
        total2
    )

    print("\nNOTE:")
    print("This analysis tracks feature locations across sampled frames.")
    print("It does not identify fixed background objects.")
    print("Repeated matches may refer to the same physical scene features.")
    print("It does not prove authenticity or event identity.")

    print("====================================")


if __name__ == "__main__":
    main()
