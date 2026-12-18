
import cv2
import numpy as np
import os


GRID_ROWS = 3
GRID_COLS = 3

NUMBER_OF_COMPARISONS = 5
TIME_INTERVAL = 2

RATIO_THRESHOLD = 0.70
RANSAC_THRESHOLD = 5.0


REGION_NAMES = [
    ["Upper Left", "Upper Centre", "Upper Right"],
    ["Middle Left", "Centre", "Middle Right"],
    ["Lower Left", "Lower Centre", "Lower Right"]
]


def read_frame(cap, timestamp, fps, total_frames):

    frame_number = int(timestamp * fps)

    if frame_number < 0 or frame_number >= total_frames:
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    if not success:
        return None

    return frame


def get_region(x, y, width, height):

    col = min(
        int(x * GRID_COLS / width),
        GRID_COLS - 1
    )

    row = min(
        int(y * GRID_ROWS / height),
        GRID_ROWS - 1
    )

    return row, col


def create_region_grid(frame):

    output = frame.copy()

    height, width = output.shape[:2]

    cell_width = width / GRID_COLS
    cell_height = height / GRID_ROWS

    for col in range(1, GRID_COLS):

        x = int(col * cell_width)

        cv2.line(
            output,
            (x, 0),
            (x, height),
            (255, 255, 255),
            2
        )

    for row in range(1, GRID_ROWS):

        y = int(row * cell_height)

        cv2.line(
            output,
            (0, y),
            (width, y),
            (255, 255, 255),
            2
        )

    return output


def create_region_counts():

    return {
        (row, col): 0
        for row in range(GRID_ROWS)
        for col in range(GRID_COLS)
    }


def print_region_results(title, counts, total):

    print("\n", title)

    print("Region              Inliers       Percentage")

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            name = REGION_NAMES[row][col]
            count = counts[(row, col)]

            percentage = (
                count / total * 100
                if total > 0 else 0
            )

            print(
                f"{name:20s} "
                f"{count:7d} "
                f"{percentage:13.2f}%"
            )


def main():

    print("TRUSTVAULT TWO-VIDEO REGIONAL FEATURE COMPARISON")

    video1_path = input(
        "Enter first video path: "
    ).strip().strip('"')

    video2_path = input(
        "Enter second video path: "
    ).strip().strip('"')

    if not os.path.isfile(video1_path):
        print("ERROR: First video not found.")
        return

    if not os.path.isfile(video2_path):
        print("ERROR: Second video not found.")
        return

    try:

        start1 = float(
            input("Enter first video starting timestamp: ")
        )

        start2 = float(
            input("Enter second video starting timestamp: ")
        )

    except ValueError:

        print("ERROR: Enter valid timestamps.")
        return

    if start1 < 0 or start2 < 0:
        print("ERROR: Timestamps cannot be negative.")
        return

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    if not cap1.isOpened() or not cap2.isOpened():

        print("ERROR: Could not open both videos.")

        cap1.release()
        cap2.release()

        return

    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)

    total_frames1 = int(
        cap1.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    total_frames2 = int(
        cap2.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps1 <= 0 or fps2 <= 0:

        print("ERROR: Invalid video FPS.")

        cap1.release()
        cap2.release()

        return

    sift = cv2.SIFT_create(nfeatures=2000)

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    total_good_matches = 0
    total_inliers = 0
    successful_comparisons = 0

    video1_region_totals = create_region_counts()
    video2_region_totals = create_region_counts()

    best_visualization = None
    best_inlier_count = -1

    print("\nAnalyzing", NUMBER_OF_COMPARISONS, "frame pairs...")

    for pair_number in range(NUMBER_OF_COMPARISONS):

        timestamp1 = start1 + pair_number * TIME_INTERVAL
        timestamp2 = start2 + pair_number * TIME_INTERVAL

        frame1 = read_frame(
            cap1,
            timestamp1,
            fps1,
            total_frames1
        )

        frame2 = read_frame(
            cap2,
            timestamp2,
            fps2,
            total_frames2
        )

        if frame1 is None or frame2 is None:

            print(
                "\nPair", pair_number + 1,
                "could not be read. Stopping."
            )

            break

        gray1 = cv2.cvtColor(
            frame1,
            cv2.COLOR_BGR2GRAY
        )

        gray2 = cv2.cvtColor(
            frame2,
            cv2.COLOR_BGR2GRAY
        )

        keypoints1, descriptors1 = sift.detectAndCompute(
            gray1,
            None
        )

        keypoints2, descriptors2 = sift.detectAndCompute(
            gray2,
            None
        )

        print("\n---------- FRAME PAIR", pair_number + 1, "----------")

        print("Video 1 timestamp:", timestamp1, "seconds")
        print("Video 2 timestamp:", timestamp2, "seconds")

        if descriptors1 is None or descriptors2 is None:

            print("Not enough descriptors in these frames.")
            continue

        if len(descriptors1) < 2 or len(descriptors2) < 2:

            print("Not enough descriptors for matching.")
            continue

        matches = matcher.knnMatch(
            descriptors1,
            descriptors2,
            k=2
        )

        good_matches = []

        for match_pair in matches:

            if len(match_pair) < 2:
                continue

            first, second = match_pair

            if first.distance < RATIO_THRESHOLD * second.distance:
                good_matches.append(first)

        print("Video 1 keypoints:", len(keypoints1))
        print("Video 2 keypoints:", len(keypoints2))
        print("Good matches:", len(good_matches))

        if len(good_matches) < 4:

            print("Not enough good matches for RANSAC.")
            continue

        source_points = np.float32([
            keypoints1[m.queryIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        target_points = np.float32([
            keypoints2[m.trainIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        homography, mask = cv2.findHomography(
            source_points,
            target_points,
            cv2.RANSAC,
            RANSAC_THRESHOLD
        )

        if homography is None or mask is None:

            print("RANSAC could not estimate a transformation.")
            continue

        if not np.all(np.isfinite(homography)):

            print("Invalid transformation.")
            continue

        inlier_flags = mask.ravel().astype(bool)

        inlier_matches = [
            match
            for match, is_inlier in zip(
                good_matches,
                inlier_flags
            )
            if is_inlier
        ]

        inlier_count = len(inlier_matches)

        outlier_count = len(good_matches) - inlier_count

        print("RANSAC inliers:", inlier_count)
        print("RANSAC outliers:", outlier_count)

        if inlier_count == 0:

            print("No geometrically consistent matches.")
            continue

        successful_comparisons += 1

        total_good_matches += len(good_matches)
        total_inliers += inlier_count

        height1, width1 = gray1.shape
        height2, width2 = gray2.shape

        pair_region1 = create_region_counts()
        pair_region2 = create_region_counts()

        for match in inlier_matches:

            x1, y1 = keypoints1[match.queryIdx].pt
            x2, y2 = keypoints2[match.trainIdx].pt

            region1 = get_region(
                x1,
                y1,
                width1,
                height1
            )

            region2 = get_region(
                x2,
                y2,
                width2,
                height2
            )

            pair_region1[region1] += 1
            pair_region2[region2] += 1

        for region in video1_region_totals:

            video1_region_totals[region] += pair_region1[region]
            video2_region_totals[region] += pair_region2[region]

        print_region_results(
            "VIDEO 1 REGIONAL INLIERS",
            pair_region1,
            inlier_count
        )

        print_region_results(
            "VIDEO 2 REGIONAL INLIERS",
            pair_region2,
            inlier_count
        )

        if inlier_count > best_inlier_count:

            best_inlier_count = inlier_count

            display_frame1 = create_region_grid(frame1)
            display_frame2 = create_region_grid(frame2)

            best_visualization = cv2.drawMatches(
                display_frame1,
                keypoints1,
                display_frame2,
                keypoints2,
                inlier_matches,
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )

    cap1.release()
    cap2.release()

    print("\n========== FINAL SUMMARY ==========")

    print("Successful comparisons:", successful_comparisons)
    print("Total good matches:", total_good_matches)
    print("Total RANSAC inliers:", total_inliers)

    if successful_comparisons == 0:

        print("No successful comparisons.")
        print("Try different timestamps or clearer frames.")
        return

    print_region_results(
        "VIDEO 1 AGGREGATE REGIONAL INLIERS",
        video1_region_totals,
        total_inliers
    )

    print_region_results(
        "VIDEO 2 AGGREGATE REGIONAL INLIERS",
        video2_region_totals,
        total_inliers
    )

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "two_video_regional_comparison.jpg"
    )

    if best_visualization is not None:

        if cv2.imwrite(output_path, best_visualization):

            print("\nBest comparison visualization saved:")
            print(output_path)

        else:

            print("\nERROR: Could not save visualization.")

    print("\nNOTE:")
    print("Each video's regions are measured independently.")
    print("The same physical area may appear in different grid cells.")
    print("Repeated matches may be counted across multiple frame pairs.")
    print("RANSAC inliers indicate geometric consistency, not authenticity.")
    print("Timestamp pairs are experimental, not confirmed synchronization.")
    print("Results do not prove video manipulation.")

    print("====================================")


if __name__ == "__main__":
    main()

