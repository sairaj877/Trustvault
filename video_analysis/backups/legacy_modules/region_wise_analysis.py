
import cv2
import numpy as np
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


def get_region(y, height):

    position = y / height

    if position < 0.35:
        return "UPPER"

    elif position < 0.65:
        return "MIDDLE"

    else:
        return "LOWER"


def analyze_frames(frame1, frame2):

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=2000)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        print("Not enough features detected.")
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
        print("Not enough good matches for RANSAC.")
        return None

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

    if matrix is None or mask is None:
        print("RANSAC could not estimate a transformation.")
        return None

    inlier_matches = [
        match
        for match, is_inlier in zip(good_matches, mask.ravel())
        if is_inlier
    ]

    return kp1, kp2, good_matches, inlier_matches


def count_regions(keypoints, matches, is_first, frame_height):

    counts = {
        "UPPER": 0,
        "MIDDLE": 0,
        "LOWER": 0
    }

    for match in matches:

        if is_first:
            y = keypoints[match.queryIdx].pt[1]
        else:
            y = keypoints[match.trainIdx].pt[1]

        region = get_region(y, frame_height)
        counts[region] += 1

    return counts


def print_region_results(title, counts, total):

    print("\n" + title)

    for region, count in counts.items():

        percentage = (count / total * 100) if total else 0

        print(
            region,
            ":",
            count,
            "matches (",
            round(percentage, 2),
            "% )"
        )


def main():

    print("TRUSTVAULT REGION-WISE FEATURE ANALYSIS")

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
        return

    kp1, kp2, good_matches, inlier_matches = result

    height1 = frame1.shape[0]
    height2 = frame2.shape[0]

    counts1 = count_regions(
        kp1, inlier_matches, True, height1
    )

    counts2 = count_regions(
        kp2, inlier_matches, False, height2
    )

    print("\n========== REGION-WISE RESULTS ==========")

    print("Good matches:", len(good_matches))
    print("RANSAC inliers:", len(inlier_matches))
    print("RANSAC outliers:", len(good_matches) - len(inlier_matches))

    print_region_results(
        "VIDEO 1 REGION DISTRIBUTION",
        counts1,
        len(inlier_matches)
    )

    print_region_results(
        "VIDEO 2 REGION DISTRIBUTION",
        counts2,
        len(inlier_matches)
    )

    output = cv2.drawMatches(
        frame1,
        kp1,
        frame2,
        kp2,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    output_path = os.path.join(
        "video_analysis",
        "region_wise_matches.jpg"
    )

    cv2.imwrite(output_path, output)

    print("\nVisualization saved:", os.path.abspath(output_path))

    print("\nNOTE:")
    print("Regions describe feature locations only.")
    print("They do not identify fixed or moving objects.")
    print("They do not prove authenticity or event identity.")

    print("==========================================")


if __name__ == "__main__":
    main()
