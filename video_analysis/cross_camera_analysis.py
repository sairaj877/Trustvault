"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from overlapping_scene_region_analysis.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os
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
    good_matches = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < overlapping_scene_region_analysis__RATIO_THRESHOLD * second.distance:
            good_matches.append(first)
    return good_matches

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
    homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, overlapping_scene_region_analysis__RANSAC_THRESHOLD)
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
    output_folder = os.path.dirname(os.path.abspath(__file__))
    successful = 0
    total_matches = 0
    total_inliers = 0
    overlap_first_values = []
    overlap_second_values = []
    best_result = None
    best_frames = None
    best_timestamps = None
    best_inliers = -1
    print('\nAnalyzing five frame pairs...')
    try:
        for index in range(overlapping_scene_region_analysis__FRAME_PAIRS):
            timestamp1 = start1 + index * overlapping_scene_region_analysis__TIME_INTERVAL
            timestamp2 = start2 + index * overlapping_scene_region_analysis__TIME_INTERVAL
            print(f'\n---------- FRAME PAIR {index + 1} ----------')
            frame1 = overlapping_scene_region_analysis__read_frame(video1, timestamp1)
            frame2 = overlapping_scene_region_analysis__read_frame(video2, timestamp2)
            if frame1 is None or frame2 is None:
                print('Could not read frame. Skipping.')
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
        output_path = os.path.join(output_folder, 'overlapping_scene_region_analysis.jpg')
        try:
            overlapping_scene_region_analysis__create_visualization(best_frames[0], best_frames[1], best_result, best_timestamps[0], best_timestamps[1], output_path)
            print('\nBest validated visualization saved:')
            print(output_path)
        except (cv2.error, OSError) as error:
            print('\nVisualization could not be saved:', error)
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
cross_camera_temporal_activity__MAX_LAG_SECONDS = 10
cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES = 20

def cross_camera_temporal_activity__extract_activity(video_path, start_time):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Could not open:', video_path)
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if fps <= 0 or frame_count <= 0:
        print('ERROR: Invalid video information.')
        cap.release()
        return None
    duration = frame_count / fps
    if start_time < 0 or start_time >= duration:
        print('ERROR: Starting timestamp is outside the video.')
        cap.release()
        return None
    timestamps = np.arange(start_time, duration, cross_camera_temporal_activity__SAMPLE_INTERVAL)
    previous_frame = None
    activity_values = []
    activity_times = []
    for timestamp in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.resize(frame, (320, 180))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if previous_frame is not None:
            difference = cv2.absdiff(previous_frame, gray)
            activity = float(np.mean(difference))
            activity_values.append(activity)
            activity_times.append(timestamp)
        previous_frame = gray
    cap.release()
    return {'activity': np.array(activity_values), 'times': np.array(activity_times), 'duration': duration}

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

def cross_camera_temporal_activity__main():
    print('=' * 55)
    print('TRUSTVAULT CROSS-CAMERA TEMPORAL ACTIVITY')
    print('=' * 55)
    video1_path = input('Enter first video path: ').strip().strip('"')
    video2_path = input('Enter second video path: ').strip().strip('"')
    try:
        start1 = float(input('Enter first video starting timestamp: '))
        start2 = float(input('Enter second video starting timestamp: '))
    except ValueError:
        print('ERROR: Enter valid timestamps.')
        return
    print('\nExtracting activity from Camera 1...')
    result1 = cross_camera_temporal_activity__extract_activity(video1_path, start1)
    if result1 is None:
        return
    print('Extracting activity from Camera 2...')
    result2 = cross_camera_temporal_activity__extract_activity(video2_path, start2)
    if result2 is None:
        return
    activity1 = result1['activity']
    activity2 = result2['activity']
    print('\n========== EXTRACTION SUMMARY ==========')
    print('Camera 1 activity samples:', len(activity1))
    print('Camera 2 activity samples:', len(activity2))
    print('Sampling interval:', cross_camera_temporal_activity__SAMPLE_INTERVAL, 'seconds')
    if len(activity1) < cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES or len(activity2) < cross_camera_temporal_activity__MIN_COMPARISON_SAMPLES:
        print('ERROR: Videos are too short for comparison.')
        return
    max_lag = int(cross_camera_temporal_activity__MAX_LAG_SECONDS / cross_camera_temporal_activity__SAMPLE_INTERVAL)
    results = []
    for lag in range(-max_lag, max_lag + 1):
        correlation = cross_camera_temporal_activity__calculate_correlation(activity1, activity2, lag)
        if correlation is not None:
            results.append((lag, correlation))
    if not results:
        print('No reliable activity correlation could be calculated.')
        return
    results.sort(key=lambda item: item[1], reverse=True)
    best_lag, best_correlation = results[0]
    print('\n========== CORRELATION RESULTS ==========')
    for lag, correlation in results[:5]:
        offset = lag * cross_camera_temporal_activity__SAMPLE_INTERVAL
        print(f'Offset: {offset:+.2f} seconds | Correlation: {correlation:.4f}')
    print('\n========== BEST RESULT ==========')
    print('Best relative time offset:', f'{best_lag * cross_camera_temporal_activity__SAMPLE_INTERVAL:+.2f} seconds')
    print('Activity correlation:', f'{best_correlation:.4f}')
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
