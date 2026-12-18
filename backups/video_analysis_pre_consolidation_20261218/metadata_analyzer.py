
import os
import cv2


def analyze_video_metadata(file_path):

    # Check whether the video file exists
    if not os.path.exists(file_path):

        return {
            "status": "ERROR",
            "message": "Video file not found."
        }

    # Open video using OpenCV
    video = cv2.VideoCapture(file_path)

    if not video.isOpened():

        video.release()

        return {
            "status": "ERROR",
            "message": "Unable to open video."
        }

    try:

        # Extract video properties
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))

        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fps = video.get(cv2.CAP_PROP_FPS)

        frame_count = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        # Calculate duration
        if fps > 0:
            duration = frame_count / fps
        else:
            duration = 0

        # Extract video codec
        fourcc_value = int(
            video.get(cv2.CAP_PROP_FOURCC)
        )

        codec = "".join(
            chr((fourcc_value >> (8 * i)) & 0xFF)
            for i in range(4)
        ).strip()

        # Extract file size
        file_size = os.path.getsize(file_path)

        # Prepare metadata
        metadata = {

            "status": "SUCCESS",

            "filename": os.path.basename(file_path),

            "file_size_bytes": file_size,

            "width": width,

            "height": height,

            "resolution": f"{width} x {height}",

            "fps": round(fps, 2),

            "frame_count": frame_count,

            "duration_seconds": round(duration, 2),

            "codec": codec if codec else "Unknown"

        }

        return metadata

    finally:

        video.release()


# =====================================
# TEST MODULE
# =====================================

if __name__ == "__main__":

    test_video = input(
        "Enter video file path: "
    ).strip().strip('"')

    result = analyze_video_metadata(test_video)

    print("\n========== VIDEO METADATA ==========")

    for key, value in result.items():

        print(f"{key}: {value}")

    print("====================================")
