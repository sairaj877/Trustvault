
import os
import cv2
import numpy as np


def extract_frame(video_path, timestamp):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open: " + video_path)

    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)

    success, frame = cap.read()

    cap.release()

    if not success:
        raise ValueError(
            "Could not read frame at " + str(timestamp) + " seconds"
        )

    return frame


def calculate_spatial_coverage(points, width, height, grid_size=4):

    if len(points) == 0:
        return {
            "occupied_cells": 0,
            "grid_coverage_percent": 0,
            "bounding_area_percent": 0
        }

    occupied_cells = set()

    for point in points:

        x, y = point

        col = min(int(x / width * grid_size), grid_size - 1)
        row = min(int(y / height * grid_size), grid_size - 1)

        occupied_cells.add((row, col))

    grid_coverage = (
        len(occupied_cells) / (grid_size * grid_size)
    ) * 100

    points_array = np.float32(points)

    x_min = np.min(points_array[:, 0])
    x_max = np.max(points_array[:, 0])
    y_min = np.min(points_array[:, 1])
    y_max = np.max(points_array[:, 1])

    bounding_area = max(0, x_max - x_min) * max(0, y_max - y_min)

    frame_area = width * height

    bounding_coverage = (
        bounding_area / frame_area
    ) * 100

    return {
        "occupied_cells": len(occupied_cells),
        "grid_coverage_percent": round(grid_coverage, 2),
        "bounding_area_percent": round(bounding_coverage, 2)
    }


def verify_spatial_matches(video1, video2, time1, time2):

    frame1 = extract_frame(video1, time1)
    frame2 = extract_frame(video2, time2)

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=1500)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    print("\n========== SPATIAL MATCH VERIFICATION ==========")

    if des1 is None or des2 is None:
        print("Not enough visual features.")
        return

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    matches = matcher.knnMatch(des1, des2, k=2)

    good_matches = []

    for pair in matches:

        if len(pair) == 2:

            first, second = pair

            if first.distance < 0.70 * second.distance:
                good_matches.append(first)

    print("Good matches:", len(good_matches))

    if len(good_matches) < 4:
        print("Not enough matches for RANSAC.")
        return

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

    if homography is None or mask is None:
        print("RANSAC could not estimate transformation.")
        return

    inlier_indices = np.where(mask.ravel() == 1)[0]

    inlier_matches = [
        good_matches[i] for i in inlier_indices
    ]

    inlier_points1 = [
        kp1[m.queryIdx].pt for m in inlier_matches
    ]

    inlier_points2 = [
        kp2[m.trainIdx].pt for m in inlier_matches
    ]

    print("RANSAC inliers:", len(inlier_matches))
    print("RANSAC outliers:", len(good_matches) - len(inlier_matches))

    height1, width1 = gray1.shape
    height2, width2 = gray2.shape

    coverage1 = calculate_spatial_coverage(
        inlier_points1, width1, height1
    )

    coverage2 = calculate_spatial_coverage(
        inlier_points2, width2, height2
    )

    print("\nVIDEO 1 SPATIAL COVERAGE")

    for key, value in coverage1.items():
        print(key + ":", value)

    print("\nVIDEO 2 SPATIAL COVERAGE")

    for key, value in coverage2.items():
        print(key + ":", value)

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
        os.path.dirname(os.path.abspath(__file__)),
        "spatial_matches.jpg"
    )

    if cv2.imwrite(output_path, output):
        print("\nVisualization saved:", output_path)

    print("\nNOTE:")
    print("Spatial coverage describes feature distribution.")
    print("It does not prove video authenticity or event identity.")

    print("================================================")


if __name__ == "__main__":

    print("TRUSTVAULT SPATIAL MATCH VERIFICATION")

    video1 = input("Enter first video path: ").strip().strip('"')
    video2 = input("Enter second video path: ").strip().strip('"')

    time1 = float(input("Enter first video timestamp: "))
    time2 = float(input("Enter second video timestamp: "))

    if not os.path.exists(video1) or not os.path.exists(video2):
        print("ERROR: Video file not found.")
    elif time1 < 0 or time2 < 0:
        print("ERROR: Timestamps cannot be negative.")
    else:
        try:
            verify_spatial_matches(
                video1, video2, time1, time2
            )
        except Exception as error:
            print("ERROR:", error)
