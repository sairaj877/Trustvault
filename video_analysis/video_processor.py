
import cv2
import os
import json


def process_video(video_path):

    if not os.path.exists(video_path):
        print("ERROR: VIDEO FILE NOT FOUND")
        return None

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        print("ERROR: CANNOT OPEN VIDEO")
        return None

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        duration = frame_count / fps if fps > 0 else 0

        metadata = {
            "filename": os.path.basename(video_path),
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_seconds": round(duration, 2)
        }

        print("\n===== VIDEO INFORMATION =====")

        for key, value in metadata.items():
            print(f"{key}: {value}")

        os.makedirs("video_analysis/frames", exist_ok=True)

        frame_number = 0
        extracted = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Extract one frame every 2 seconds
            interval = max(int(fps * 2), 1)

            if frame_number % interval == 0:

                filename = (
                    f"video_analysis/frames/frame_{extracted}.jpg"
                )

                cv2.imwrite(filename, frame)
                extracted += 1

            frame_number += 1

        with open(
            "video_analysis/video_metadata.json", "w"
        ) as file:
            json.dump(metadata, file, indent=4)

        print("\nVIDEO PROCESSING COMPLETED")
        print("Frames extracted:", extracted)

        return metadata
    finally:
        cap.release()


if __name__ == "__main__":

    video_path = input("Enter video path: ")

    process_video(video_path)
