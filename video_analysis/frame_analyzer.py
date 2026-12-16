
import os
import cv2
import hashlib


def calculate_frame_hash(frame):

    # Convert frame into bytes
    frame_bytes = frame.tobytes()

    # Generate SHA-256 fingerprint
    frame_hash = hashlib.sha256(frame_bytes).hexdigest()

    return frame_hash


def analyze_video_frames(file_path, interval_seconds=5):

    if not os.path.exists(file_path):

        return {
            "status": "ERROR",
            "message": "Video file not found."
        }

    video = cv2.VideoCapture(file_path)

    if not video.isOpened():

        video.release()

        return {
            "status": "ERROR",
            "message": "Unable to open video."
        }

    frames_data = []

    try:

        fps = video.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or interval_seconds <= 0:

            return {
                "status": "ERROR",
                "message": "Invalid FPS or interval."
            }

        duration = total_frames / fps

        # Select frames at regular intervals
        current_time = 0

        while current_time < duration:

            frame_number = int(current_time * fps)

            video.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            )

            success, frame = video.read()

            if not success:
                break

            height, width = frame.shape[:2]

            frame_hash = calculate_frame_hash(frame)

            # Calculate average brightness
            gray_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            brightness = round(
                gray_frame.mean(),
                2
            )

            frame_information = {

                "timestamp_seconds": round(
                    current_time, 2
                ),

                "frame_number": frame_number,

                "width": width,

                "height": height,

                "frame_sha256": frame_hash,

                "average_brightness": brightness

            }

            frames_data.append(frame_information)

            current_time += interval_seconds

        return {

            "status": "SUCCESS",

            "filename": os.path.basename(file_path),

            "total_video_frames": total_frames,

            "frames_analyzed": len(frames_data),

            "analysis_interval_seconds": interval_seconds,

            "frame_details": frames_data

        }

    finally:

        video.release()


# =====================================
# TEST MODULE
# =====================================

if __name__ == "__main__":

    video_path = input(
        "Enter video file path: "
    ).strip().strip('"')

    result = analyze_video_frames(video_path)

    print("\n========== FRAME ANALYSIS ==========")

    for key, value in result.items():

        if key == "frame_details":

            print("\nFRAME DETAILS:")

            for frame in value:

                print("\n-------------------------")

                for detail, detail_value in frame.items():

                    print(
                        f"{detail}: {detail_value}"
                    )

        else:

            print(f"{key}: {value}")

    print("\n====================================")
