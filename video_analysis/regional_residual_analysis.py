
import cv2
import numpy as np
import os


FB_ERROR_THRESHOLD = 1.5
RESIDUAL_THRESHOLD = 1.5
NUMBER_OF_TRANSITIONS = 5

GRID_ROWS = 3
GRID_COLS = 3

MINIMUM_VALID_TRACKS = 3
MINIMUM_RANSAC_INLIERS = 3


def get_region(x, y, width, height):

    col = min(
        max(int(x * GRID_COLS / width), 0),
        GRID_COLS - 1
    )

    row = min(
        max(int(y * GRID_ROWS / height), 0),
        GRID_ROWS - 1
    )

    names = [
        ["Upper Left", "Upper Centre", "Upper Right"],
        ["Middle Left", "Centre", "Middle Right"],
        ["Lower Left", "Lower Centre", "Lower Right"]
    ]

    return row, col, names[row][col]


def main():

    print("TRUSTVAULT REGIONAL RESIDUAL ANALYSIS")

    video_path = input("Enter video path: ").strip().strip('"')

    if not os.path.isfile(video_path):
        print("ERROR: Video file not found.")
        return

    try:
        start_time = float(
            input("Enter starting timestamp in seconds: ")
        )
    except ValueError:
        print("ERROR: Invalid timestamp.")
        return

    if not np.isfinite(start_time) or start_time < 0:
        print("ERROR: Invalid timestamp.")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    try:

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if not np.isfinite(fps) or fps <= 0:
            print("ERROR: Invalid video FPS.")
            return

        start_frame = int(start_time * fps)

        if start_frame + NUMBER_OF_TRANSITIONS >= total_frames:
            print("ERROR: Not enough frames from this timestamp.")
            return

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        success, previous_frame = cap.read()

        if not success:
            print("ERROR: Could not read starting frame.")
            return

        previous_gray = cv2.cvtColor(
            previous_frame,
            cv2.COLOR_BGR2GRAY
        )

        height, width = previous_gray.shape

        points = cv2.goodFeaturesToTrack(
            previous_gray,
            maxCorners=500,
            qualityLevel=0.01,
            minDistance=7,
            blockSize=7
        )

        if points is None or len(points) < MINIMUM_VALID_TRACKS:
            print("ERROR: Not enough features detected.")
            return

        points = points.reshape(-1, 2)

        track_ids = np.arange(len(points))

        residual_sum = np.zeros(len(points))
        residual_max = np.zeros(len(points))

        high_residual_count = np.zeros(
            len(points),
            dtype=int
        )

        observation_count = np.zeros(
            len(points),
            dtype=int
        )

        successful_pairs = 0

        final_frame = None
        final_points = None

        print("\nInitial features detected:", len(points))
        print("Grid:", GRID_ROWS, "rows x", GRID_COLS, "columns")
        print("Forward-backward threshold:", FB_ERROR_THRESHOLD)
        print("Elevated residual threshold:", RESIDUAL_THRESHOLD)

        for pair_number in range(
            1,
            NUMBER_OF_TRANSITIONS + 1
        ):

            success, current_frame = cap.read()

            if not success:
                print("Could not read next frame.")
                break

            current_gray = cv2.cvtColor(
                current_frame,
                cv2.COLOR_BGR2GRAY
            )

            current_height, current_width = current_gray.shape

            if (
                current_width != width or
                current_height != height
            ):
                print("ERROR: Frame dimensions changed.")
                break

            forward_points, forward_status, _ = (
                cv2.calcOpticalFlowPyrLK(
                    previous_gray,
                    current_gray,
                    points.reshape(-1, 1, 2),
                    None
                )
            )

            if forward_points is None or forward_status is None:
                print("Forward tracking failed.")
                break

            forward_points = forward_points.reshape(-1, 2)

            backward_points, backward_status, _ = (
                cv2.calcOpticalFlowPyrLK(
                    current_gray,
                    previous_gray,
                    forward_points.reshape(-1, 1, 2),
                    None
                )
            )

            if backward_points is None or backward_status is None:
                print("Backward tracking failed.")
                break

            backward_points = backward_points.reshape(-1, 2)

            forward_ok = forward_status.flatten() == 1
            backward_ok = backward_status.flatten() == 1

            fb_errors = np.linalg.norm(
                points - backward_points,
                axis=1
            )

            inside_frame = (
                (forward_points[:, 0] >= 0) &
                (forward_points[:, 0] < current_width) &
                (forward_points[:, 1] >= 0) &
                (forward_points[:, 1] < current_height)
            )

            valid = (
                forward_ok &
                backward_ok &
                inside_frame &
                np.isfinite(fb_errors) &
                (fb_errors <= FB_ERROR_THRESHOLD)
            )

            old_valid = points[valid]
            new_valid = forward_points[valid]

            valid_ids = track_ids[valid]

            valid_sum = residual_sum[valid].copy()
            valid_max = residual_max[valid].copy()

            valid_high = high_residual_count[valid].copy()

            valid_observations = observation_count[valid].copy()

            print(
                "\n---------- FRAME PAIR",
                pair_number,
                "----------"
            )

            print("Input tracks:", len(points))
            print("Validated tracks:", len(new_valid))
            print("Rejected tracks:", int(np.sum(~valid)))

            if len(old_valid) < MINIMUM_VALID_TRACKS:
                print("Not enough validated points.")
                break

            matrix, mask = cv2.estimateAffinePartial2D(
                old_valid,
                new_valid,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0
            )

            if matrix is None or mask is None:
                print("Camera transformation estimation failed.")
                break

            if not np.all(np.isfinite(matrix)):
                print("Invalid camera transformation.")
                break

            inlier_count = int(np.sum(mask))

            if inlier_count < MINIMUM_RANSAC_INLIERS:
                print("Not enough RANSAC inliers.")
                break

            predicted = cv2.transform(
                old_valid.reshape(-1, 1, 2),
                matrix
            ).reshape(-1, 2)

            residuals = np.linalg.norm(
                new_valid - predicted,
                axis=1
            )

            if not np.all(np.isfinite(residuals)):
                print("Invalid residual values.")
                break

            valid_sum += residuals

            valid_max = np.maximum(
                valid_max,
                residuals
            )

            valid_high += (
                residuals > RESIDUAL_THRESHOLD
            ).astype(int)

            valid_observations += 1

            successful_pairs += 1

            print("RANSAC inliers:", inlier_count)

            print(
                "Average residual:",
                round(float(np.mean(residuals)), 3),
                "pixels"
            )

            print(
                "Elevated residual tracks:",
                int(np.sum(residuals > RESIDUAL_THRESHOLD))
            )

            points = new_valid
            track_ids = valid_ids

            residual_sum = valid_sum
            residual_max = valid_max

            high_residual_count = valid_high
            observation_count = valid_observations

            previous_gray = current_gray

            final_frame = current_frame.copy()
            final_points = new_valid.copy()

        if successful_pairs == 0 or len(track_ids) == 0:
            print("\nNo usable analysis results.")
            return

        average_residual = (
            residual_sum /
            np.maximum(observation_count, 1)
        )

        persistent = high_residual_count >= 2

        print("\n========== REGIONAL ANALYSIS ==========")

        print("Successful transitions:", successful_pairs)
        print("Remaining tracks:", len(track_ids))

        print(
            "Tracks with repeated elevated residual:",
            int(np.sum(persistent))
        )

        region_data = {}

        for row in range(GRID_ROWS):

            for col in range(GRID_COLS):

                region_data[(row, col)] = {
                    "name": get_region(
                        col * width / GRID_COLS,
                        row * height / GRID_ROWS,
                        width,
                        height
                    )[2],

                    "total": 0,
                    "persistent": 0,
                    "average_residual_sum": 0.0
                }

        for point, is_persistent, avg_residual in zip(
            final_points,
            persistent,
            average_residual
        ):

            x, y = point

            row, col, _ = get_region(
                x,
                y,
                width,
                height
            )

            region = region_data[(row, col)]

            region["total"] += 1

            if is_persistent:
                region["persistent"] += 1

            region["average_residual_sum"] += float(
                avg_residual
            )

        print("\n---------- REGION RESULTS ----------")

        print(
            "Region | Total Tracks | Repeated Elevated | "
            "Percentage | Average Residual"
        )

        for row in range(GRID_ROWS):

            for col in range(GRID_COLS):

                region = region_data[(row, col)]

                total = region["total"]
                repeated = region["persistent"]

                percentage = (
                    repeated / total * 100
                    if total > 0 else 0
                )

                region_average = (
                    region["average_residual_sum"] / total
                    if total > 0 else 0
                )

                print(
                    f"{region['name']:15s} | "
                    f"{total:12d} | "
                    f"{repeated:17d} | "
                    f"{percentage:9.2f}% | "
                    f"{region_average:16.3f} px"
                )

        # Create visualization

        output = final_frame.copy()

        cell_width = width / GRID_COLS
        cell_height = height / GRID_ROWS

        for col in range(1, GRID_COLS):

            x = int(col * cell_width)

            cv2.line(
                output,
                (x, 0),
                (x, height),
                (255, 255, 255),
                1
            )

        for row in range(1, GRID_ROWS):

            y = int(row * cell_height)

            cv2.line(
                output,
                (0, y),
                (width, y),
                (255, 255, 255),
                1
            )

        for point, high_count in zip(
            final_points,
            high_residual_count
        ):

            x, y = np.round(point).astype(int)

            if high_count >= 2:
                color = (255, 0, 255)

            elif high_count == 1:
                color = (0, 165, 255)

            else:
                color = (0, 255, 0)

            cv2.circle(
                output,
                (x, y),
                4,
                color,
                2
            )

        # Add region labels

        for row in range(GRID_ROWS):

            for col in range(GRID_COLS):

                region = region_data[(row, col)]

                label = (
                    f"{region['persistent']}/"
                    f"{region['total']}"
                )

                x = int(col * cell_width) + 5
                y = int(row * cell_height) + 20

                cv2.putText(
                    output,
                    label,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "regional_residual_analysis.jpg"
        )

        if cv2.imwrite(output_path, output):

            print(
                "\nVisualization saved:",
                output_path
            )

        else:

            print("\nERROR: Could not save visualization.")

        print("\nVISUALIZATION LEGEND:")
        print("Green = No repeated elevated residual")
        print("Orange = Elevated residual in one transition")
        print("Magenta = Elevated residual in 2 or more transitions")
        print("White lines = Nine image regions")
        print("Region label = Repeated elevated tracks / total tracks")

        print("\nNOTE:")
        print("Regions describe final image locations.")
        print("Residuals are measured after estimated camera motion.")
        print("Repeated residuals do not prove object movement.")
        print("Results are experimental, not proof of manipulation.")

        print("=======================================")

    finally:
        cap.release()


if __name__ == "__main__":
    main()
