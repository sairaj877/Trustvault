"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""
import matplotlib
matplotlib.use("Agg")

try:
    from .cross_camera_analysis import (
        cross_camera_temporal_activity__extract_activity as extract_activity,
        cross_camera_temporal_activity__calculate_correlation as calculate_correlation,
        cross_camera_temporal_activity__SAMPLE_INTERVAL as SAMPLE_INTERVAL,
        cross_camera_temporal_activity__MAX_LAG_SECONDS as MAX_LAG_SECONDS,
        cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES as MIN_COMPARISON_SAMPLES,
    )
except ImportError:
    from cross_camera_analysis import (
        cross_camera_temporal_activity__extract_activity as extract_activity,
        cross_camera_temporal_activity__calculate_correlation as calculate_correlation,
        cross_camera_temporal_activity__SAMPLE_INTERVAL as SAMPLE_INTERVAL,
        cross_camera_temporal_activity__MAX_LAG_SECONDS as MAX_LAG_SECONDS,
        cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES as MIN_COMPARISON_SAMPLES,
    )

# --- Consolidated from visualize_matches.py; symbols keep a source prefix. ---
import os
import cv2
import numpy as np

def visualize_matches__visualize_video_matches(video1_path, video2_path, timestamp_seconds=5):
    if not os.path.exists(video1_path):
        print('ERROR: First video not found.')
        return
    if not os.path.exists(video2_path):
        print('ERROR: Second video not found.')
        return
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    try:
        if not cap1.isOpened() or not cap2.isOpened():
            print('ERROR: Could not open videos.')
            return
        cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        success1, frame1 = cap1.read()
        success2, frame2 = cap2.read()
        if not success1 or not success2:
            print('ERROR: Could not read video frames.')
            return
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=1000)
        keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)
        if descriptors1 is None or descriptors2 is None:
            print('Not enough features to visualize.')
            return
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
        good_matches = []
        for pair in matches:
            if len(pair) == 2:
                first, second = pair
                if first.distance < 0.75 * second.distance:
                    good_matches.append(first)
        print('\n========== MATCH VISUALIZATION ==========')
        print('Video 1 keypoints:', len(keypoints1))
        print('Video 2 keypoints:', len(keypoints2))
        print('Good matches:', len(good_matches))
        output = cv2.drawMatches(frame1, keypoints1, frame2, keypoints2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'orb_matches.jpg')
        saved = cv2.imwrite(output_path, output)
        if saved:
            print('\nVisualization saved successfully.')
            print('Image path:', output_path)
        else:
            print('\nERROR: Could not save visualization.')
        if len(good_matches) >= 4:
            points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 5.0)
            if homography is not None and mask is not None:
                inlier_matches = [match for match, is_inlier in zip(good_matches, mask.ravel()) if is_inlier]
                print('RANSAC inliers:', len(inlier_matches))
                print('RANSAC outliers:', len(good_matches) - len(inlier_matches))
            else:
                print('RANSAC could not estimate a transformation.')
        else:
            print('Not enough matches for RANSAC.')
        print('=========================================')
    finally:
        cap1.release()
        cap2.release()

# --- Consolidated from cross_camera_activity_visualization.py; symbols keep a source prefix. ---
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def cross_camera_activity_visualization__align_activity(first, second, lag):
    if lag > 0:
        a = first[:-lag]
        b = second[lag:]
    elif lag < 0:
        a = first[-lag:]
        b = second[:lag]
    else:
        a = first
        b = second
    length = min(len(a), len(b))
    return (a[:length], b[:length])

def cross_camera_activity_visualization__main():
    print('=' * 55)
    print('TRUSTVAULT CROSS-CAMERA ACTIVITY VISUALIZATION')
    print('=' * 55)
    video1_path = input('Enter first video path: ').strip().strip('"')
    video2_path = input('Enter second video path: ').strip().strip('"')
    try:
        start1 = float(input('Enter first video starting timestamp: '))
        start2 = float(input('Enter second video starting timestamp: '))
    except ValueError:
        print('ERROR: Enter valid timestamps.')
        return
    print('\nExtracting Camera 1 activity...')
    result1 = extract_activity(video1_path, start1)
    if result1 is None:
        return
    print('Extracting Camera 2 activity...')
    result2 = extract_activity(video2_path, start2)
    if result2 is None:
        return
    activity1 = result1['activity']
    activity2 = result2['activity']
    if len(activity1) < MIN_COMPARISON_SAMPLES or len(activity2) < MIN_COMPARISON_SAMPLES:
        print('ERROR: Not enough activity samples.')
        return
    max_lag = int(MAX_LAG_SECONDS / SAMPLE_INTERVAL)
    results = []
    for lag in range(-max_lag, max_lag + 1):
        correlation = calculate_correlation(activity1, activity2, lag)
        if correlation is not None:
            results.append((lag, correlation))
    if not results:
        print('No valid correlation found.')
        return
    results.sort(key=lambda item: item[1], reverse=True)
    best_lag, best_correlation = results[0]
    aligned1, aligned2 = cross_camera_activity_visualization__align_activity(activity1, activity2, best_lag)
    if len(aligned1) < MIN_COMPARISON_SAMPLES:
        print('ERROR: Insufficient aligned samples.')
        return
    time1 = np.arange(len(activity1)) * SAMPLE_INTERVAL
    time2 = np.arange(len(activity2)) * SAMPLE_INTERVAL
    aligned_time = np.arange(len(aligned1)) * SAMPLE_INTERVAL
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    fig.suptitle('TRUSTVAULT - Cross-Camera Activity Analysis', fontsize=15)
    axes[0].plot(time1, activity1, label='Camera 1', linewidth=1.5)
    axes[0].plot(time2, activity2, label='Camera 2', linewidth=1.5)
    axes[0].set_title('Activity Before Time Alignment')
    axes[0].set_xlabel('Elapsed time from selected starting point (seconds)')
    axes[0].set_ylabel('Visual activity score')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(aligned_time, aligned1, label='Camera 1 - aligned', linewidth=1.5)
    axes[1].plot(aligned_time, aligned2, label='Camera 2 - aligned', linewidth=1.5)
    axes[1].set_title('Activity After Estimated Time Alignment')
    axes[1].set_xlabel('Matched comparison time (seconds)')
    axes[1].set_ylabel('Visual activity score')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.figtext(0.5, 0.01, f'Estimated offset: {best_lag * SAMPLE_INTERVAL:+.2f} s | Correlation: {best_correlation:.4f}', ha='center', fontsize=11)
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cross_camera_activity_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print('\n========== VISUALIZATION RESULTS ==========')
    print('Best relative offset:', f'{best_lag * SAMPLE_INTERVAL:+.2f} seconds')
    print('Correlation:', f'{best_correlation:.4f}')
    print('Aligned samples:', len(aligned1))
    print('\nVisualization saved:')
    print(output_path)
    print('\nNOTE:')
    print('The graph compares visual activity patterns.')
    print('Similar patterns do not prove the same event.')
    print('Different camera angles can affect activity scores.')
    print('The estimated offset is not confirmed synchronization.')
    print('Results are experimental, not proof of authenticity.')
    print('=' * 55)
    plt.show()

def main():
    options = {"1": "cross-camera activity plot", "2": "feature-match visualization"}
    for key, label in options.items(): print(f"{key}) {label}")
    choice = input("Choose visualization: ").strip()
    if choice == "1": return cross_camera_activity_visualization__main()
    if choice == "2":
        first = input("First video path: ").strip().strip('\"')
        second = input("Second video path: ").strip().strip('\"')
        timestamp = float(input("Timestamp seconds: "))
        return visualize_matches__visualize_video_matches(first, second, timestamp)
    print("Unknown mode.")

if __name__ == "__main__": main()

visualize_feature_matches = visualize_matches__visualize_video_matches
align_activity_profiles = cross_camera_activity_visualization__align_activity
