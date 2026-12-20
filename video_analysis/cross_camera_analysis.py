"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from overlapping_scene_region_analysis.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from video_analysis.comparison_safety import create_pair_run_dir, validate_camera_pair
from video_analysis.feature_matching import _estimate_homography, _ratio_test_matches
overlapping_scene_region_analysis__FEATURE_LIMIT = 2500
overlapping_scene_region_analysis__RATIO_THRESHOLD = 0.72
overlapping_scene_region_analysis__RANSAC_THRESHOLD = 5.0
overlapping_scene_region_analysis__MINIMUM_MATCHES = 12
overlapping_scene_region_analysis__MINIMUM_INLIERS = 10
overlapping_scene_region_analysis__MINIMUM_INLIER_RATIO = 0.25
overlapping_scene_region_analysis__MINIMUM_SPATIAL_COVERAGE = 0.005
overlapping_scene_region_analysis__MINIMUM_GRID_CELLS = 2
overlapping_scene_region_analysis__MINIMUM_PROJECTED_AREA_RATIO = 0.05
overlapping_scene_region_analysis__MAXIMUM_PROJECTED_AREA_RATIO = 20.0
overlapping_scene_region_analysis__FRAME_PAIRS = 5
overlapping_scene_region_analysis__TIME_INTERVAL = 2

def overlapping_scene_region_analysis__read_frame(video, timestamp):
    video.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success, frame = video.read()
    if not success or frame is None:
        return None
    if frame.size == 0:
        return None
    return frame

def overlapping_scene_region_analysis__get_features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=overlapping_scene_region_analysis__FEATURE_LIMIT)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if keypoints is None:
        keypoints = []
    return (keypoints, descriptors)

def overlapping_scene_region_analysis__match_features(descriptors1, descriptors2):
    if descriptors1 is None or descriptors2 is None:
        return []
    if len(descriptors1) < 2 or len(descriptors2) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(descriptors1, descriptors2, k=2)
    return _ratio_test_matches(pairs, overlapping_scene_region_analysis__RATIO_THRESHOLD)

def overlapping_scene_region_analysis__calculate_spatial_coverage(points, width, height):
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 3 or width <= 0 or height <= 0:
        return (0.0, 0)
    hull = cv2.convexHull(points)
    hull_area = abs(cv2.contourArea(hull))
    coverage = hull_area / float(width * height)
    grid_cells = set()
    for point in points:
        x, y = point
        column = min(2, max(0, int(x / width * 3)))
        row = min(2, max(0, int(y / height * 3)))
        grid_cells.add((row, column))
    return (coverage, len(grid_cells))

def overlapping_scene_region_analysis__corners_for_frame(width, height):
    return np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]).reshape(-1, 1, 2)

def overlapping_scene_region_analysis__calculate_overlap(frame1, frame2, keypoints1, keypoints2, good_matches):
    if len(good_matches) < overlapping_scene_region_analysis__MINIMUM_MATCHES:
        return (None, 'Not enough good matches')
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    if not np.all(np.isfinite(points1)):
        return (None, 'Invalid Camera 1 feature coordinates')
    if not np.all(np.isfinite(points2)):
        return (None, 'Invalid Camera 2 feature coordinates')
    homography, mask = _estimate_homography(
        keypoints1, keypoints2, good_matches,
        ransac_threshold=overlapping_scene_region_analysis__RANSAC_THRESHOLD,
    )
    if homography is None or mask is None:
        return (None, 'Homography estimation failed')
    if not np.all(np.isfinite(homography)):
        return (None, 'Invalid homography values')
    inlier_mask = mask.ravel().astype(bool)
    inlier_count = int(np.sum(inlier_mask))
    outlier_count = len(good_matches) - inlier_count
    inlier_ratio = inlier_count / len(good_matches)
    if inlier_count < overlapping_scene_region_analysis__MINIMUM_INLIERS:
        return (None, 'Too few RANSAC inliers')
    if inlier_ratio < overlapping_scene_region_analysis__MINIMUM_INLIER_RATIO:
        return (None, 'RANSAC inlier ratio is too low')
    height1, width1 = frame1.shape[:2]
    height2, width2 = frame2.shape[:2]
    if min(width1, height1, width2, height2) <= 0:
        return (None, 'Invalid frame dimensions')
    inlier_points1 = points1[inlier_mask].reshape(-1, 2)
    inlier_points2 = points2[inlier_mask].reshape(-1, 2)
    coverage1, cells1 = overlapping_scene_region_analysis__calculate_spatial_coverage(inlier_points1, width1, height1)
    coverage2, cells2 = overlapping_scene_region_analysis__calculate_spatial_coverage(inlier_points2, width2, height2)
    if coverage1 < overlapping_scene_region_analysis__MINIMUM_SPATIAL_COVERAGE:
        return (None, 'Camera 1 matches are too concentrated')
    if coverage2 < overlapping_scene_region_analysis__MINIMUM_SPATIAL_COVERAGE:
        return (None, 'Camera 2 matches are too concentrated')
    if cells1 < overlapping_scene_region_analysis__MINIMUM_GRID_CELLS:
        return (None, 'Camera 1 matches occupy too few grid cells')
    if cells2 < overlapping_scene_region_analysis__MINIMUM_GRID_CELLS:
        return (None, 'Camera 2 matches occupy too few grid cells')
    projected_points = cv2.perspectiveTransform(points1[inlier_mask], homography).reshape(-1, 2)
    if not np.all(np.isfinite(projected_points)):
        return (None, 'Invalid projected feature coordinates')
    errors = np.linalg.norm(projected_points - inlier_points2, axis=1)
    median_error = float(np.median(errors))
    if not np.isfinite(median_error):
        return (None, 'Invalid reprojection error')
    if median_error > overlapping_scene_region_analysis__RANSAC_THRESHOLD:
        return (None, 'Median reprojection error is too high')
    corners1 = overlapping_scene_region_analysis__corners_for_frame(width1, height1)
    corners2 = overlapping_scene_region_analysis__corners_for_frame(width2, height2)
    projected_corners = cv2.perspectiveTransform(corners1, homography)
    if not np.all(np.isfinite(projected_corners)):
        return (None, 'Projected camera boundary is invalid')
    projected_corners = projected_corners.astype(np.float32)
    if not cv2.isContourConvex(projected_corners):
        return (None, 'Projected camera boundary is not convex')
    projected_area = abs(cv2.contourArea(projected_corners))
    frame2_area = float(width2 * height2)
    if projected_area < 1:
        return (None, 'Projected camera area is too small')
    area_ratio = projected_area / frame2_area
    if not np.isfinite(area_ratio):
        return (None, 'Invalid projected area ratio')
    if area_ratio < overlapping_scene_region_analysis__MINIMUM_PROJECTED_AREA_RATIO:
        return (None, 'Projected camera area is unusually small')
    if area_ratio > overlapping_scene_region_analysis__MAXIMUM_PROJECTED_AREA_RATIO:
        return (None, 'Projected camera area is unusually large')
    intersection_area, intersection_polygon = cv2.intersectConvexConvex(projected_corners, corners2)
    overlap_area = max(0.0, float(intersection_area))
    if overlap_area <= 0:
        return (None, 'Projected camera boundary does not overlap')
    overlap_first = overlap_area / projected_area * 100
    overlap_second = overlap_area / frame2_area * 100
    overlap_first = min(100.0, max(0.0, overlap_first))
    overlap_second = min(100.0, max(0.0, overlap_second))
    return ({'homography': homography, 'inliers': inlier_count, 'outliers': outlier_count, 'good_matches': len(good_matches), 'inlier_ratio': inlier_ratio, 'median_error': median_error, 'coverage1': coverage1, 'coverage2': coverage2, 'cells1': cells1, 'cells2': cells2, 'projected_corners': projected_corners, 'intersection_polygon': intersection_polygon, 'overlap_first': overlap_first, 'overlap_second': overlap_second, 'area_ratio': area_ratio}, None)

def overlapping_scene_region_analysis__create_visualization(frame1, frame2, result, timestamp1, timestamp2, output_path):
    view1 = frame1.copy()
    view2 = frame2.copy()
    projected = np.round(result['projected_corners']).astype(np.int32)
    cv2.polylines(view2, [projected], True, (0, 255, 255), 3)
    polygon = result['intersection_polygon']
    if polygon is not None and len(polygon) >= 3:
        polygon = np.round(polygon).astype(np.int32)
        cv2.polylines(view2, [polygon], True, (255, 255, 0), 3)
    cv2.putText(view1, f'Camera 1 - {timestamp1:.1f}s', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(view2, f'Camera 2 - {timestamp2:.1f}s', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    common_height = min(view1.shape[0], view2.shape[0])
    width1 = int(view1.shape[1] * common_height / view1.shape[0])
    width2 = int(view2.shape[1] * common_height / view2.shape[0])
    view1 = cv2.resize(view1, (width1, common_height))
    view2 = cv2.resize(view2, (width2, common_height))
    combined = np.hstack((view1, view2))
    cv2.putText(combined, 'Yellow: projected Camera 1 boundary', (10, common_height - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(combined, 'Cyan: estimated intersection', (10, common_height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    saved = cv2.imwrite(output_path, combined)
    if not saved:
        raise OSError('Could not save overlap visualization')

def overlapping_scene_region_analysis__main():
    print('TRUSTVAULT IMPROVED SCENE OVERLAP ANALYSIS')
    video1_path = input('Enter first video path: ').strip().strip('"')
    video2_path = input('Enter second video path: ').strip().strip('"')
    try:
        pair_name = validate_camera_pair(video1_path, video2_path)
    except ValueError as error:
        print('ERROR:', error)
        return
    try:
        start1 = float(input('Enter first video starting timestamp: '))
        start2 = float(input('Enter second video starting timestamp: '))
    except ValueError:
        print('Invalid timestamp.')
        return
    if not np.isfinite(start1) or not np.isfinite(start2):
        print('Timestamps must be finite numbers.')
        return
    if start1 < 0 or start2 < 0:
        print('Timestamps cannot be negative.')
        return
    print('Start values select video-local sample positions; they are not verified recording timestamps.')
    if not os.path.isfile(video1_path):
        print('ERROR: First video file does not exist.')
        return
    if not os.path.isfile(video2_path):
        print('ERROR: Second video file does not exist.')
        return
    video1 = cv2.VideoCapture(video1_path)
    video2 = cv2.VideoCapture(video2_path)
    if not video1.isOpened() or not video2.isOpened():
        print('ERROR: Could not open one or both videos.')
        video1.release()
        video2.release()
        return
    output_folder = create_pair_run_dir(Path(__file__).resolve().parent / 'results' / 'scene_overlap', video1_path, video2_path)
    print('Camera pair:', pair_name)
    successful = 0
    total_matches = 0
    total_inliers = 0
    overlap_first_values = []
    overlap_second_values = []
    best_result = None
    best_frames = None
    best_timestamps = None
    best_inliers = -1
    attempted = 0
    rejected_frames = 0
    observations = []
    print('\nAnalyzing five frame pairs...')
    try:
        for index in range(overlapping_scene_region_analysis__FRAME_PAIRS):
            attempted += 1
            timestamp1 = start1 + index * overlapping_scene_region_analysis__TIME_INTERVAL
            timestamp2 = start2 + index * overlapping_scene_region_analysis__TIME_INTERVAL
            print(f'\n---------- FRAME PAIR {index + 1} ----------')
            frame1 = overlapping_scene_region_analysis__read_frame(video1, timestamp1)
            frame2 = overlapping_scene_region_analysis__read_frame(video2, timestamp2)
            if frame1 is None or frame2 is None:
                print('Could not read frame. Skipping.')
                rejected_frames += 1
                continue
            keypoints1, descriptors1 = overlapping_scene_region_analysis__get_features(frame1)
            keypoints2, descriptors2 = overlapping_scene_region_analysis__get_features(frame2)
            print('Camera 1 keypoints:', len(keypoints1))
            print('Camera 2 keypoints:', len(keypoints2))
            good_matches = overlapping_scene_region_analysis__match_features(descriptors1, descriptors2)
            print('Good matches:', len(good_matches))
            result, error = overlapping_scene_region_analysis__calculate_overlap(frame1, frame2, keypoints1, keypoints2, good_matches)
            if result is None:
                print('COMPARISON REJECTED:', error)
                continue
            successful += 1
            total_matches += result['good_matches']
            total_inliers += result['inliers']
            overlap_first_values.append(result['overlap_first'])
            overlap_second_values.append(result['overlap_second'])
            print('RANSAC inliers:', result['inliers'])
            print('RANSAC outliers:', result['outliers'])
            print('Inlier ratio:', f"{result['inlier_ratio'] * 100:.2f}%")
            print('Median reprojection error:', f"{result['median_error']:.2f} pixels")
            print('Camera 1 spatial coverage:', f"{result['coverage1'] * 100:.2f}%")
            print('Camera 2 spatial coverage:', f"{result['coverage2'] * 100:.2f}%")
            print('Estimated projected-boundary intersection / projected Camera 1 area:', f"{result['overlap_first']:.2f}%")
            print('Estimated projected-boundary intersection / Camera 2 frame area:', f"{result['overlap_second']:.2f}%")
            observations.append({
                'frame_pair_index': index + 1,
                'sample_times_seconds': [timestamp1, timestamp2],
                'good_matches': result['good_matches'],
                'ransac_inliers': result['inliers'],
                'inlier_ratio': result['inlier_ratio'],
                'spatial_coverage': [result['coverage1'], result['coverage2']],
                'estimated_overlap_percent': [result['overlap_first'], result['overlap_second']],
            })
            if result['inliers'] > best_inliers:
                best_inliers = result['inliers']
                best_result = result
                best_frames = (frame1.copy(), frame2.copy())
                best_timestamps = (timestamp1, timestamp2)
    except cv2.error as error:
        print('\nOpenCV analysis error:', error)
    finally:
        video1.release()
        video2.release()
    print('\n========== FINAL SUMMARY ==========')
    print('Validated comparisons:', successful)
    print('Total good matches:', total_matches)
    print('Total RANSAC inliers:', total_inliers)
    if successful > 0:
        print('Average estimated projected-boundary intersection relative to projected Camera 1 area:', f'{np.mean(overlap_first_values):.2f}%')
        print('Average estimated projected-boundary intersection relative to Camera 2 frame area:', f'{np.mean(overlap_second_values):.2f}%')
    else:
        print('No comparisons passed geometric validation.')
    if best_result is not None:
        output_path = str(output_folder / 'overlapping_scene_region_analysis.jpg')
        try:
            overlapping_scene_region_analysis__create_visualization(best_frames[0], best_frames[1], best_result, best_timestamps[0], best_timestamps[1], output_path)
            print('\nBest validated visualization saved:')
            print(output_path)
        except (cv2.error, OSError) as error:
            print('\nVisualization could not be saved:', error)
    scene_report = {
        'camera_pair': pair_name,
        'inputs': [os.path.abspath(video1_path), os.path.abspath(video2_path)],
        'video_local_sample_starts_seconds': [start1, start2],
        'timestamp_reliability': 'User-entered video-local sample positions; not verified recording timestamps.',
        'attempted_frame_pairs': attempted,
        'unreadable_frame_pairs': rejected_frames,
        'validated_frame_pairs': successful,
        'observations': observations,
        'total_good_matches': total_matches,
        'total_ransac_inliers': total_inliers,
        'best_observation': ({
            'sample_times_seconds': list(best_timestamps),
            'good_matches': best_result['good_matches'],
            'inliers': best_result['inliers'],
            'inlier_ratio': best_result['inlier_ratio'],
            'spatial_coverage': [best_result['coverage1'], best_result['coverage2']],
            'estimated_overlap_percent': [best_result['overlap_first'], best_result['overlap_second']],
        } if best_result is not None else None),
        'assessment': 'INCONCLUSIVE',
        'limitation': 'Geometric overlap estimates do not establish a shared event, identity, or authenticity.',
    }
    (output_folder / 'scene_overlap_summary.json').write_text(json.dumps(scene_report, indent=2), encoding='utf-8')
    print('\nIMPORTANT:')
    print('Homography estimates a planar projective relationship.')
    print('Different camera angles can cause parallax.')
    print('Projected overlap is not a complete 3D scene measurement.')
    print('These results do not prove video authenticity.')
    print('===================================')

# --- Consolidated from cross_camera_temporal_activity.py; symbols keep a source prefix. ---
import cv2
import numpy as np
cross_camera_temporal_activity__SAMPLE_INTERVAL = 0.5
# Wider search range follows Phase 3's configured horizon; no acceptance threshold changes.
cross_camera_temporal_activity__MAX_LAG_SECONDS = 30
cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES = 20

def cross_camera_temporal_activity__extract_activity(video_path, start_time=0.0, sample_interval=cross_camera_temporal_activity__SAMPLE_INTERVAL):
    if not np.isfinite(start_time) or start_time < 0:
        raise ValueError('Video-local sample start must be a finite non-negative number.')
    if not np.isfinite(sample_interval) or sample_interval <= 0:
        raise ValueError('Activity sample interval must be finite and positive.')
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        print('ERROR: Could not open:', video_path)
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(fps) or fps <= 0 or not np.isfinite(frame_count) or frame_count <= 0:
            raise ValueError('Invalid video FPS or frame count.')
        duration = frame_count / fps
        if start_time >= duration:
            raise ValueError('Video-local sample start is outside the video duration.')
        timestamps = np.arange(start_time, duration, sample_interval)
        activity_values, activity_times, activity_slots = [], [], []
        previous_frame = None
        previous_slot = None
        for slot, timestamp in enumerate(timestamps):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
            success, frame = cap.read()
            if not success or frame is None or frame.size == 0:
                previous_frame = None
                previous_slot = None
                continue
            frame = cv2.resize(frame, (320, 180))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous_frame is not None and slot == previous_slot + 1:
                activity_values.append(float(np.mean(cv2.absdiff(previous_frame, gray))))
                activity_times.append(float(timestamp))
                activity_slots.append(slot)
            previous_frame, previous_slot = gray, slot
        return {
            'activity': np.asarray(activity_values, dtype=np.float64),
            'times': np.asarray(activity_times, dtype=np.float64),
            'slots': np.asarray(activity_slots, dtype=np.int64),
            'duration': float(duration),
            'sample_interval': float(sample_interval),
            'sample_start_seconds': float(start_time),
            'timestamp_reliability': 'VIDEO_LOCAL_SAMPLE_POSITION; NOT A RECORDING TIMESTAMP',
        }
    finally:
        cap.release()

def cross_camera_temporal_activity__calculate_correlation(first, second, lag):
    if lag > 0:
        start_first = 0
        start_second = lag
    elif lag < 0:
        start_first = -lag
        start_second = 0
    else:
        start_first = 0
        start_second = 0
    available_first = len(first) - start_first
    available_second = len(second) - start_second
    comparison_length = min(available_first, available_second)
    if comparison_length < cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES:
        return None
    a = first[start_first:start_first + comparison_length]
    b = second[start_second:start_second + comparison_length]
    if len(a) != len(b):
        return None
    if len(a) < cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES:
        return None
    if np.std(a) < 1e-06 or np.std(b) < 1e-06:
        return None
    correlation = np.corrcoef(a, b)[0, 1]
    if not np.isfinite(correlation):
        return None
    return float(correlation)

def cross_camera_temporal_activity__evaluate_offsets(result_a, result_b, max_lag_seconds, sample_interval=None):
    """Compare only matching sample slots; missing samples are never compressed."""
    interval = (result_a.get('sample_interval', cross_camera_temporal_activity__SAMPLE_INTERVAL)
                if sample_interval is None else sample_interval)
    if (not np.isfinite(interval) or interval <= 0 or not np.isfinite(max_lag_seconds)
            or max_lag_seconds < 0):
        raise ValueError('Offset search and sample interval must be non-negative/positive finite values.')
    values_a = {int(slot): float(value) for slot, value in zip(result_a['slots'], result_a['activity'])}
    values_b = {int(slot): float(value) for slot, value in zip(result_b['slots'], result_b['activity'])}
    start_delta = float(result_b.get('sample_start_seconds', 0.0) - result_a.get('sample_start_seconds', 0.0))
    steps = int(max_lag_seconds / interval)
    rows = []
    for lag_steps in range(-steps, steps + 1):
        shared_slots = sorted(slot for slot in values_a if slot + lag_steps in values_b)
        a = [values_a[slot] for slot in shared_slots]
        b = [values_b[slot + lag_steps] for slot in shared_slots]
        correlation = None
        if len(a) >= cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES:
            correlation = cross_camera_temporal_activity__calculate_correlation(a, b, 0)
        rows.append({
            'offset_seconds': round(start_delta + lag_steps * interval, 6),
            'lag_from_sample_windows_seconds': round(lag_steps * interval, 6),
            'overlap_samples': len(shared_slots),
            'overlap_seconds': round(len(shared_slots) * interval, 6),
            'correlation': correlation,
            'status': 'CANDIDATE' if correlation is not None else 'INSUFFICIENT DATA OR VARIATION',
        })
    return rows

def cross_camera_temporal_activity__write_results(pair_name, result_a, result_b, rows, inputs=None):
    output_folder = create_pair_run_dir(Path(__file__).resolve().parent / 'results' / 'activity', pair_name.split('_vs_')[0], pair_name.split('_vs_')[1])
    csv_path = output_folder / 'activity_offset_scores.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['offset_seconds', 'lag_from_sample_windows_seconds', 'overlap_samples', 'overlap_seconds', 'correlation', 'status'])
        writer.writeheader()
        writer.writerows(rows)
    usable = [row for row in rows if row['correlation'] is not None]
    best = max(usable, key=lambda row: (row['correlation'], row['overlap_samples'])) if usable else None
    report = {
        'camera_pair': pair_name,
        'inputs': inputs or [],
        'video_local_sample_starts_seconds': [result_a['sample_start_seconds'], result_b['sample_start_seconds']],
        'timestamp_reliability': 'Manual start inputs select video-local sample positions; they are not verified recording timestamps.',
        'sample_interval_seconds': result_a['sample_interval'],
        'tested_offset_range_seconds': [
            result_b['sample_start_seconds'] - result_a['sample_start_seconds'] - cross_camera_temporal_activity__MAX_LAG_SECONDS,
            result_b['sample_start_seconds'] - result_a['sample_start_seconds'] + cross_camera_temporal_activity__MAX_LAG_SECONDS,
        ],
        'best_candidate': best,
        'assessment': 'INCONCLUSIVE',
        'reason': 'Activity correlation alone is not sufficient evidence to classify a cross-camera event match.',
        'offset_results': rows,
    }
    (output_folder / 'activity_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    figure, axis = plt.subplots(figsize=(10, 5))
    offsets = [row['offset_seconds'] for row in usable]
    correlations = [row['correlation'] for row in usable]
    if usable:
        axis.plot(offsets, correlations, marker='o')
    axis.set(title='Exploratory cross-camera activity correlation', xlabel='Relative offset (seconds)', ylabel='Pearson correlation', ylim=(-1.05, 1.05))
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(output_folder / 'activity_offset_correlations.png', dpi=140)
    plt.close(figure)
    return output_folder, report

def cross_camera_temporal_activity__main():
    print('=' * 55)
    print('TRUSTVAULT CROSS-CAMERA TEMPORAL ACTIVITY')
    print('=' * 55)
    video1_path = input('Enter first video path: ').strip().strip('"')
    video2_path = input('Enter second video path: ').strip().strip('"')
    try:
        pair_name = validate_camera_pair(video1_path, video2_path)
    except ValueError as error:
        print('ERROR:', error)
        return
    try:
        start1 = float(input('Enter first video-local sample start in seconds (default 0): ') or 0)
        start2 = float(input('Enter second video-local sample start in seconds (default 0): ') or 0)
    except ValueError:
        print('ERROR: Enter valid video-local sample positions.')
        return
    print('These inputs select sample positions only; they are not verified recording timestamps.')
    print('\nExtracting activity from Camera 1...')
    try:
        result1 = cross_camera_temporal_activity__extract_activity(video1_path, start1)
    except (ValueError, cv2.error, OSError) as error:
        print('ERROR extracting Camera 1 activity:', error)
        return
    if result1 is None:
        return
    print('Extracting activity from Camera 2...')
    try:
        result2 = cross_camera_temporal_activity__extract_activity(video2_path, start2)
    except (ValueError, cv2.error, OSError) as error:
        print('ERROR extracting Camera 2 activity:', error)
        return
    if result2 is None:
        return
    activity1 = result1['activity']
    activity2 = result2['activity']
    print('\n========== EXTRACTION SUMMARY ==========')
    print('Camera 1 activity samples:', len(activity1))
    print('Camera 2 activity samples:', len(activity2))
    print('Sampling interval:', cross_camera_temporal_activity__SAMPLE_INTERVAL, 'seconds')
    if len(activity1) < cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES or len(activity2) < cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES:
        print('Insufficient activity samples for the minimum overlap rule; writing an inconclusive result.')
    results = cross_camera_temporal_activity__evaluate_offsets(
        result1, result2, cross_camera_temporal_activity__MAX_LAG_SECONDS
    )
    usable = [row for row in results if row['correlation'] is not None]
    if not usable:
        print('No reliable activity correlation could be calculated.')
        output_folder, report = cross_camera_temporal_activity__write_results(pair_name, result1, result2, results, [os.path.abspath(video1_path), os.path.abspath(video2_path)])
        print('INCONCLUSIVE: insufficient overlapping activity data. Results:', output_folder)
        return
    usable.sort(key=lambda row: (row['correlation'], row['overlap_samples']), reverse=True)
    best = usable[0]
    print('\n========== CORRELATION RESULTS ==========')
    for row in usable[:5]:
        print(f"Offset: {row['offset_seconds']:+.2f} seconds | Correlation: {row['correlation']:.4f} | Overlap: {row['overlap_samples']} samples / {row['overlap_seconds']:.1f}s")
    print('\n========== BEST RESULT ==========')
    print('Best relative video-local offset candidate:', f"{best['offset_seconds']:+.2f} seconds")
    print('Activity correlation:', f"{best['correlation']:.4f}")
    print('Overlap:', f"{best['overlap_samples']} samples / {best['overlap_seconds']:.1f} seconds")
    output_folder, report = cross_camera_temporal_activity__write_results(pair_name, result1, result2, results, [os.path.abspath(video1_path), os.path.abspath(video2_path)])
    print('Assessment: INCONCLUSIVE (activity alone is not sufficient evidence).')
    print('Pair-specific results:', output_folder)
    print('\nNOTE:')
    print('This compares changes in visual activity over time.')
    print('It does not identify the same person or object.')
    print('Different camera views can produce different activity scores.')
    print('Lighting changes and camera movement can affect correlation.')
    print('A high correlation does not prove the videos are authentic.')
    print('A low correlation does not prove the videos show different events.')
    print('Results are experimental, not proof of manipulation.')
    print('=' * 55)

def main():
    options = {"1": ("overlapping scene estimation", overlapping_scene_region_analysis__main),
               "2": ("cross-camera activity profile", cross_camera_temporal_activity__main)}
    for key, (label, _) in options.items(): print(f"{key}) {label}")
    choice = input("Choose analysis: ").strip()
    if choice in options: return options[choice][1]()
    print("Unknown mode.")

if __name__ == "__main__": main()

estimate_scene_overlap = overlapping_scene_region_analysis__calculate_overlap
extract_cross_camera_activity = cross_camera_temporal_activity__extract_activity
correlate_cross_camera_activity = cross_camera_temporal_activity__calculate_correlation
