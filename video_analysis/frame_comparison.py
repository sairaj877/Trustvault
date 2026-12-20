"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from frame_comparator.py; symbols keep a source prefix. ---
import os
import cv2

def frame_comparator__compare_video_frames(video1_path, video2_path, interval_seconds=5):
    if not os.path.exists(video1_path):
        return {'status': 'ERROR', 'message': 'First video not found.'}
    if not os.path.exists(video2_path):
        return {'status': 'ERROR', 'message': 'Second video not found.'}
    video1 = cv2.VideoCapture(video1_path)
    video2 = cv2.VideoCapture(video2_path)
    if not video1.isOpened() or not video2.isOpened():
        video1.release()
        video2.release()
        return {'status': 'ERROR', 'message': 'Unable to open one or both videos.'}
    comparison_results = []
    try:
        fps1 = video1.get(cv2.CAP_PROP_FPS)
        fps2 = video2.get(cv2.CAP_PROP_FPS)
        frames1 = int(video1.get(cv2.CAP_PROP_FRAME_COUNT))
        frames2 = int(video2.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps1 <= 0 or fps2 <= 0 or interval_seconds <= 0:
            return {'status': 'ERROR', 'message': 'Invalid FPS or interval.'}
        duration1 = frames1 / fps1
        duration2 = frames2 / fps2
        common_duration = min(duration1, duration2)
        current_time = 0
        while current_time < common_duration:
            frame_number1 = int(current_time * fps1)
            frame_number2 = int(current_time * fps2)
            video1.set(cv2.CAP_PROP_POS_FRAMES, frame_number1)
            video2.set(cv2.CAP_PROP_POS_FRAMES, frame_number2)
            success1, frame1 = video1.read()
            success2, frame2 = video2.read()
            if not success1 or not success2:
                break
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            difference = cv2.absdiff(gray1, gray2)
            average_difference = float(difference.mean())
            comparison_results.append({'timestamp_seconds': round(current_time, 2), 'frame1_number': frame_number1, 'frame2_number': frame_number2, 'average_pixel_difference': round(average_difference, 2)})
            current_time += interval_seconds
        return {'status': 'SUCCESS', 'video1': os.path.basename(video1_path), 'video2': os.path.basename(video2_path), 'frames_compared': len(comparison_results), 'comparison_details': comparison_results}
    finally:
        video1.release()
        video2.release()

# --- Consolidated from frame_comparison.py; symbols keep a source prefix. ---
import cv2
import os
import numpy as np

def frame_comparison__compare_videos(video1, video2):
    cap1 = cv2.VideoCapture(video1)
    cap2 = cv2.VideoCapture(video2)
    try:
        if not cap1.isOpened() or not cap2.isOpened():
            print('ERROR: Unable to open videos')
            return
        fps1 = cap1.get(cv2.CAP_PROP_FPS)
        fps2 = cap2.get(cv2.CAP_PROP_FPS)
        print('===== VIDEO COMPARISON =====')
        print('Camera A FPS:', fps1)
        print('Camera B FPS:', fps2)
        count = 0
        similarities = []
        while count < 10:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            if not ret1 or not ret2:
                break
            frame1 = cv2.resize(frame1, (320, 240))
            frame2 = cv2.resize(frame2, (320, 240))
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            score = cv2.matchTemplate(gray1, gray2, cv2.TM_CCOEFF_NORMED)[0][0]
            similarities.append(float(score))
            print(f'Frame {count + 1}: Visual similarity score = {score:.3f}')
            count += 1
    finally:
        cap1.release()
        cap2.release()

    if similarities:
        print('\nAverage visual similarity:', round(np.mean(similarities), 3))
    print('\nCOMPARISON COMPLETED')

def main():
    print("Frame comparison modes: 1) pixel difference  2) template diagnostic")
    choice = input("Choose mode: ").strip()
    first = input("First video path: ").strip().strip('\"')
    second = input("Second video path: ").strip().strip('\"')
    if choice == "1":
        interval = float(input("Sampling interval seconds [5]: ") or "5")
        return frame_comparator__compare_video_frames(first, second, interval)
    if choice == "2":
        return frame_comparison__compare_videos(first, second)
    print("Unknown mode.")

if __name__ == "__main__":
    main()

compare_pixel_differences = frame_comparator__compare_video_frames
compare_template_frames = frame_comparison__compare_videos
