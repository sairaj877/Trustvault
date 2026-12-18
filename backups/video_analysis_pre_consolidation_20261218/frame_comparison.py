
import cv2
import os
import numpy as np


def compare_videos(video1, video2):

    cap1 = cv2.VideoCapture(video1)
    cap2 = cv2.VideoCapture(video2)

    if not cap1.isOpened() or not cap2.isOpened():
        print("ERROR: Unable to open videos")
        return

    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)

    print("===== VIDEO COMPARISON =====")

    print("Camera A FPS:", fps1)
    print("Camera B FPS:", fps2)

    count = 0
    similarities = []

    while count < 10:

        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if not ret1 or not ret2:
            break

        # Resize both frames to equal dimensions
        frame1 = cv2.resize(frame1, (320, 240))
        frame2 = cv2.resize(frame2, (320, 240))

        # Convert frames to grayscale
        gray1 = cv2.cvtColor(
            frame1, cv2.COLOR_BGR2GRAY
        )

        gray2 = cv2.cvtColor(
            frame2, cv2.COLOR_BGR2GRAY
        )

        # Calculate structural similarity
        score = cv2.matchTemplate(
            gray1,
            gray2,
            cv2.TM_CCOEFF_NORMED
        )[0][0]

        similarities.append(float(score))

        print(
            f"Frame {count + 1}: "
            f"Visual similarity score = {score:.3f}"
        )

        count += 1

    cap1.release()
    cap2.release()

    if similarities:
        print(
            "\nAverage visual similarity:",
            round(np.mean(similarities), 3)
        )

    print("\nCOMPARISON COMPLETED")


if __name__ == "__main__":

    video1 = input("Enter Camera A video path: ")
    video2 = input("Enter Camera B video path: ")

    compare_videos(video1, video2)

