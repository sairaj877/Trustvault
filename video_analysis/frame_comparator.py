
import os
import cv2


def compare_video_frames(
    video1_path,
    video2_path,
    interval_seconds=5
):

    # Check whether both files exist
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
            "message": "Unable to open one or both videos."
        }

    comparison_results = []

    try:

        fps1 = video1.get(cv2.CAP_PROP_FPS)
        fps2 = video2.get(cv2.CAP_PROP_FPS)

        frames1 = int(
            video1.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        frames2 = int(
            video2.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if (
            fps1 <= 0
            or fps2 <= 0
            or interval_seconds <= 0
        ):

            return {
                "status": "ERROR",
                "message": "Invalid FPS or interval."
            }

        duration1 = frames1 / fps1
        duration2 = frames2 / fps2

        common_duration = min(
            duration1,
            duration2
        )

        current_time = 0

        while current_time < common_duration:

            # Select corresponding frames
            frame_number1 = int(current_time * fps1)
            frame_number2 = int(current_time * fps2)

            video1.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number1
            )

            video2.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number2
            )

            success1, frame1 = video1.read()
            success2, frame2 = video2.read()

            if not success1 or not success2:
                break

            # Resize both frames to equal dimensions
            frame2 = cv2.resize(
                frame2,
                (frame1.shape[1], frame1.shape[0])
            )

            # Convert frames to grayscale
            gray1 = cv2.cvtColor(
                frame1,
                cv2.COLOR_BGR2GRAY
            )

            gray2 = cv2.cvtColor(
                frame2,
                cv2.COLOR_BGR2GRAY
            )

            # Calculate average pixel difference
            difference = cv2.absdiff(
                gray1,
                gray2
            )

            average_difference = float(
                difference.mean()
            )

            # Store comparison result
            comparison_results.append({

                "timestamp_seconds": round(
                    current_time, 2
                ),

                "frame1_number": frame_number1,

                "frame2_number": frame_number2,

                "average_pixel_difference": round(
                    average_difference, 2
                )

            })

            current_time += interval_seconds

        return {

            "status": "SUCCESS",

            "video1": os.path.basename(video1_path),

            "video2": os.path.basename(video2_path),

            "frames_compared": len(comparison_results),

            "comparison_details": comparison_results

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

    result = compare_video_frames(
        video1,
        video2
    )

    print("\n========== VIDEO COMPARISON ==========")

    for key, value in result.items():

        if key == "comparison_details":

            print("\nFRAME COMPARISON:")

            for frame in value:

                print("\n-------------------------")

                for detail, detail_value in frame.items():

                    print(f"{detail}: {detail_value}")

        else:

            print(f"{key}: {value}")

    print("\n======================================")
