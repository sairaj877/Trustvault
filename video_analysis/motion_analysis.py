"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from motion_feature_tracking.py; symbols keep a source prefix. ---
import cv2
import os
import numpy as np

def motion_feature_tracking__extract_frames(video_path, timestamp):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Cannot open video.')
        return (None, None)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success1, frame1 = cap.read()
    if not success1:
        cap.release()
        return (None, None)
    success2, frame2 = cap.read()
    cap.release()
    if not success2:
        return (None, None)
    return (frame1, frame2)

def motion_feature_tracking__track_features(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(gray1, maxCorners=300, qualityLevel=0.01, minDistance=7, blockSize=7)
    if points is None:
        print('No features detected.')
        return None
    next_points, status, errors = cv2.calcOpticalFlowPyrLK(gray1, gray2, points, None)
    if next_points is None or status is None:
        print('Optical flow tracking failed.')
        return None
    good_old = points[status.flatten() == 1]
    good_new = next_points[status.flatten() == 1]
    return (good_old, good_new, errors)

def motion_feature_tracking__main():
    print('TRUSTVAULT MOTION FEATURE TRACKING')
    video_path = input('Enter video path: ').strip().strip('"')
    timestamp = float(input('Enter starting timestamp in seconds: '))
    frame1, frame2 = motion_feature_tracking__extract_frames(video_path, timestamp)
    if frame1 is None or frame2 is None:
        print('Could not extract consecutive frames.')
        return
    result = motion_feature_tracking__track_features(frame1, frame2)
    if result is None:
        return
    good_old, good_new, errors = result
    print('\n========== TRACKING RESULTS ==========')
    print('Detected and tracked features:', len(good_old))
    if len(good_old) > 0:
        movements = np.linalg.norm(good_new - good_old, axis=1)
        print('Average image displacement:', round(float(np.mean(movements)), 2), 'pixels')
        print('Maximum image displacement:', round(float(np.max(movements)), 2), 'pixels')
        print('Minimum image displacement:', round(float(np.min(movements)), 2), 'pixels')
    output = frame2.copy()
    for old, new in zip(good_old, good_new):
        x1, y1 = old.ravel().astype(int)
        x2, y2 = new.ravel().astype(int)
        cv2.circle(output, (x2, y2), 4, (0, 255, 0), -1)
        cv2.line(output, (x1, y1), (x2, y2), (0, 255, 255), 1)
    output_path = os.path.join('video_analysis', 'motion_feature_tracking.jpg')
    cv2.imwrite(output_path, output)
    print('\nVisualization saved:', os.path.abspath(output_path))
    print('\nNOTE:')
    print('Image displacement includes camera movement.')
    print('It does not directly identify moving objects.')
    print('Camera motion compensation is needed for that.')
    print('======================================')

# --- Consolidated from forward_backward_tracking_validation.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os
forward_backward_tracking_validation__FB_ERROR_THRESHOLD = 1.5

def forward_backward_tracking_validation__main():
    print('TRUSTVAULT FORWARD-BACKWARD TRACKING VALIDATION')
    video_path = input('Enter video path: ').strip().strip('"')
    if not os.path.exists(video_path):
        print('ERROR: Video file not found.')
        return
    try:
        start_time = float(input('Enter starting timestamp in seconds: '))
    except ValueError:
        print('ERROR: Invalid timestamp.')
        return
    if start_time < 0:
        print('ERROR: Timestamp cannot be negative.')
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Could not open video.')
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        print('ERROR: Invalid video FPS.')
        cap.release()
        return
    start_frame = int(start_time * fps)
    if start_frame + 5 >= total_frames:
        print('ERROR: Not enough frames from this timestamp.')
        cap.release()
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    success, previous_frame = cap.read()
    if not success:
        print('ERROR: Could not read starting frame.')
        cap.release()
        return
    previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(previous_gray, maxCorners=500, qualityLevel=0.01, minDistance=7, blockSize=7)
    if points is None or len(points) < 3:
        print('ERROR: Not enough features detected.')
        cap.release()
        return
    points = points.reshape(-1, 2)
    track_ids = np.arange(len(points))
    cumulative_residual = np.zeros(len(points))
    print('\nInitial features detected:', len(points))
    print('Forward-backward threshold:', forward_backward_tracking_validation__FB_ERROR_THRESHOLD, 'pixels')
    print('Analyzing 5 consecutive frame transitions...')
    successful_pairs = 0
    total_rejected = 0
    final_frame = None
    final_inliers = None
    final_outliers = None
    final_rejected = None
    final_predictions = None
    final_valid_points = None
    for pair_number in range(1, 6):
        success, current_frame = cap.read()
        if not success:
            print('Could not read next frame.')
            break
        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        forward_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, points.reshape(-1, 1, 2), None)
        if forward_points is None or forward_status is None:
            print('Forward tracking failed at pair:', pair_number)
            break
        forward_points = forward_points.reshape(-1, 2)
        backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, forward_points.reshape(-1, 1, 2), None)
        if backward_points is None or backward_status is None:
            print('Backward tracking failed at pair:', pair_number)
            break
        backward_points = backward_points.reshape(-1, 2)
        forward_ok = forward_status.flatten() == 1
        backward_ok = backward_status.flatten() == 1
        fb_errors = np.linalg.norm(points - backward_points, axis=1)
        height, width = current_gray.shape
        inside_frame = (forward_points[:, 0] >= 0) & (forward_points[:, 0] < width) & (forward_points[:, 1] >= 0) & (forward_points[:, 1] < height)
        valid = forward_ok & backward_ok & inside_frame & np.isfinite(fb_errors) & (fb_errors <= forward_backward_tracking_validation__FB_ERROR_THRESHOLD)
        rejected = ~valid
        valid_old = points[valid]
        valid_new = forward_points[valid]
        valid_ids = track_ids[valid]
        valid_cumulative = cumulative_residual[valid]
        rejected_points = forward_points[rejected]
        rejected_count = int(np.sum(rejected))
        total_rejected += rejected_count
        print('\n---------- FRAME PAIR', pair_number, '----------')
        print('Input tracks:', len(points))
        print('Accepted tracks:', len(valid_new))
        print('Rejected tracks:', rejected_count)
        if np.any(valid):
            print('Average forward-backward error:', round(float(np.mean(fb_errors[valid])), 3), 'pixels')
        if len(valid_old) < 3:
            print('Not enough validated tracks for camera estimation.')
            break
        matrix, mask = cv2.estimateAffinePartial2D(valid_old, valid_new, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if matrix is None or mask is None:
            print('Camera transformation estimation failed.')
            break
        if not np.all(np.isfinite(matrix)):
            print('Invalid camera transformation.')
            break
        predicted = cv2.transform(valid_old.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        residuals = valid_new - predicted
        residual_magnitudes = np.linalg.norm(residuals, axis=1)
        camera_magnitudes = np.linalg.norm(predicted - valid_old, axis=1)
        inliers = mask.flatten() == 1
        outliers = ~inliers
        valid_cumulative += residual_magnitudes
        successful_pairs += 1
        print('RANSAC inliers:', int(np.sum(inliers)))
        print('RANSAC outliers:', int(np.sum(outliers)))
        print('Average camera movement:', round(float(np.mean(camera_magnitudes)), 2), 'pixels')
        print('Average residual movement:', round(float(np.mean(residual_magnitudes)), 2), 'pixels')
        print('Average accumulated residual:', round(float(np.mean(valid_cumulative)), 2), 'pixels')
        final_frame = current_frame.copy()
        final_inliers = valid_new[inliers].copy()
        final_outliers = valid_new[outliers].copy()
        final_rejected = rejected_points.copy()
        final_predictions = predicted.copy()
        final_valid_points = valid_new.copy()
        final_mask = inliers.copy()
        points = valid_new
        track_ids = valid_ids
        cumulative_residual = valid_cumulative
        previous_gray = current_gray
    cap.release()
    print('\n========== VALIDATION SUMMARY ==========')
    print('Successful transitions:', successful_pairs)
    print('Total rejected track instances:', total_rejected)
    print('Remaining tracks:', len(points))
    if len(cumulative_residual) > 0:
        print('Average accumulated residual:', round(float(np.mean(cumulative_residual)), 2), 'pixels')
        print('Maximum accumulated residual:', round(float(np.max(cumulative_residual)), 2), 'pixels')
    if successful_pairs > 0:
        output = final_frame.copy()
        for point in final_inliers:
            x, y = np.round(point).astype(int)
            cv2.circle(output, (x, y), 3, (0, 255, 0), -1)
        for point in final_outliers:
            x, y = np.round(point).astype(int)
            cv2.circle(output, (x, y), 5, (0, 165, 255), 2)
        for point in final_rejected:
            x, y = np.round(point).astype(int)
            cv2.circle(output, (x, y), 5, (255, 0, 255), 2)
        for predicted, actual in zip(final_predictions, final_valid_points):
            px, py = np.round(predicted).astype(int)
            x, y = np.round(actual).astype(int)
            cv2.arrowedLine(output, (px, py), (x, y), (0, 0, 255), 2, tipLength=0.3)
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forward_backward_tracking_validation.jpg')
        if cv2.imwrite(output_path, output):
            print('\nVisualization saved:', output_path)
        else:
            print('\nERROR: Could not save visualization.')
    print('\nVISUALIZATION LEGEND:')
    print('Green = Validated RANSAC inliers')
    print('Orange = Validated RANSAC outliers')
    print('Magenta = Forward-backward rejected tracks')
    print('Red arrows = Residual movement')
    print('\nNOTE:')
    print('Forward-backward validation checks tracking consistency.')
    print('It does not guarantee that a track is correct.')
    print('Rejected tracks are not automatically moving objects.')
    print('Results are experimental, not proof of manipulation.')
    print('==========================================')

# --- Consolidated from camera_motion_compensation.py; symbols keep a source prefix. ---
import os
import csv
import cv2
import numpy as np
from datetime import datetime
camera_motion_compensation__MINIMUM_TRACKED_POINTS = 8
camera_motion_compensation__MINIMUM_INLIERS = 6
camera_motion_compensation__MAXIMUM_FEATURES = 500
camera_motion_compensation__RANSAC_THRESHOLD = 3.0

def camera_motion_compensation__calculate_stats(values, label):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        print(label + ': No valid values.')
        return
    print(label + ' average:', round(float(np.mean(values)), 2))
    print(label + ' maximum:', round(float(np.max(values)), 2))

def camera_motion_compensation__read_frame_at(cap, timestamp, fps):
    frame_number = int(round(timestamp * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()
    if not success or frame is None:
        return None
    return frame

def camera_motion_compensation__estimate_camera_motion(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    points1 = cv2.goodFeaturesToTrack(gray1, maxCorners=camera_motion_compensation__MAXIMUM_FEATURES, qualityLevel=0.01, minDistance=7, blockSize=7)
    if points1 is None or len(points1) < camera_motion_compensation__MINIMUM_TRACKED_POINTS:
        return {'status': 'FAILED', 'reason': 'Not enough features detected.'}
    points2, status, error = cv2.calcOpticalFlowPyrLK(gray1, gray2, points1, None)
    if points2 is None or status is None:
        return {'status': 'FAILED', 'reason': 'Feature tracking failed.'}
    valid = status.flatten() == 1
    good_old = points1[valid].reshape(-1, 2)
    good_new = points2[valid].reshape(-1, 2)
    tracked_count = len(good_old)
    if tracked_count < camera_motion_compensation__MINIMUM_TRACKED_POINTS:
        return {'status': 'FAILED', 'reason': 'Too few successfully tracked points.', 'tracked': tracked_count}
    matrix, inlier_mask = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=camera_motion_compensation__RANSAC_THRESHOLD)
    if matrix is None or inlier_mask is None:
        return {'status': 'FAILED', 'reason': 'Camera transformation could not be estimated.', 'tracked': tracked_count}
    if not np.all(np.isfinite(matrix)):
        return {'status': 'FAILED', 'reason': 'Invalid transformation matrix.', 'tracked': tracked_count}
    inliers = inlier_mask.flatten() == 1
    outliers = ~inliers
    inlier_count = int(np.sum(inliers))
    inlier_ratio = inlier_count / tracked_count
    if inlier_count < camera_motion_compensation__MINIMUM_INLIERS:
        return {'status': 'FAILED', 'reason': 'Too few RANSAC inliers.', 'tracked': tracked_count, 'inliers': inlier_count, 'inlier_ratio': inlier_ratio}
    predicted_points = cv2.transform(good_old.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    residuals = good_new - predicted_points
    residual_displacements = np.linalg.norm(residuals, axis=1)
    camera_displacements = np.linalg.norm(predicted_points - good_old, axis=1)
    translation_x = float(matrix[0, 2])
    translation_y = float(matrix[1, 2])
    rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    scale = float(np.sqrt(matrix[0, 0] ** 2 + matrix[1, 0] ** 2))
    return {'status': 'SUCCESS', 'matrix': matrix, 'old_points': good_old, 'new_points': good_new, 'predicted_points': predicted_points, 'inliers': inliers, 'outliers': outliers, 'tracked': tracked_count, 'inlier_count': inlier_count, 'outlier_count': int(np.sum(outliers)), 'inlier_ratio': inlier_ratio, 'camera_displacements': camera_displacements, 'residual_displacements': residual_displacements, 'translation_x': translation_x, 'translation_y': translation_y, 'rotation': rotation, 'scale': scale}

def camera_motion_compensation__create_visualization(frame, result, output_path):
    output = frame.copy()
    for old, new, predicted, is_inlier in zip(result['old_points'], result['new_points'], result['predicted_points'], result['inliers']):
        x, y = np.round(new).astype(int)
        px, py = np.round(predicted).astype(int)
        if is_inlier:
            cv2.circle(output, (x, y), 3, (0, 255, 0), -1)
            cv2.arrowedLine(output, (px, py), (x, y), (0, 0, 255), 2, tipLength=0.3)
        else:
            cv2.circle(output, (x, y), 5, (0, 165, 255), 2)
            cv2.arrowedLine(output, (px, py), (x, y), (255, 0, 0), 2, tipLength=0.3)
    return cv2.imwrite(output_path, output)

def camera_motion_compensation__print_result(result):
    if result['status'] != 'SUCCESS':
        print('ANALYSIS FAILED:', result.get('reason', 'Unknown error.'))
        return
    print('\n---------- CAMERA MOVEMENT ----------')
    print('Estimated horizontal translation:', round(result['translation_x'], 2), 'pixels')
    print('Estimated vertical translation:', round(result['translation_y'], 2), 'pixels')
    print('Estimated rotation:', round(result['rotation'], 2), 'degrees')
    print('Estimated scale:', round(result['scale'], 4))
    print('\n---------- TRACKING QUALITY ----------')
    print('Tracked points:', result['tracked'])
    print('RANSAC inliers:', result['inlier_count'])
    print('RANSAC outliers:', result['outlier_count'])
    print('Inlier ratio:', round(result['inlier_ratio'], 3))
    print('\n---------- RESIDUAL MOVEMENT ----------')
    camera_motion_compensation__calculate_stats(result['residual_displacements'][result['inliers']], 'Inlier residual movement')
    camera_motion_compensation__calculate_stats(result['residual_displacements'][result['outliers']], 'Outlier residual movement')

def camera_motion_compensation__run_single_timestamp(cap, fps, output_folder):
    try:
        timestamp = float(input('Enter timestamp in seconds: '))
    except ValueError:
        print('ERROR: Enter a valid timestamp.')
        return
    if timestamp < 0:
        print('ERROR: Timestamp cannot be negative.')
        return
    frame1 = camera_motion_compensation__read_frame_at(cap, timestamp, fps)
    frame2 = camera_motion_compensation__read_frame_at(cap, timestamp + 1 / fps, fps)
    if frame1 is None or frame2 is None:
        print('ERROR: Could not read the requested frames.')
        return
    result = camera_motion_compensation__estimate_camera_motion(frame1, frame2)
    camera_motion_compensation__print_result(result)
    if result['status'] == 'SUCCESS':
        output_path = os.path.join(output_folder, 'camera_motion_single.jpg')
        if camera_motion_compensation__create_visualization(frame2, result, output_path):
            print('\nVisualization saved:', output_path)
        else:
            print('\nERROR: Could not save visualization.')

def camera_motion_compensation__run_sequence(cap, fps, duration_seconds, output_folder):
    try:
        start_time = float(input('Enter starting timestamp in seconds: '))
        duration = float(input('Enter analysis duration in seconds: '))
        interval = float(input('Enter sampling interval in seconds (example 2): '))
    except ValueError:
        print('ERROR: Enter valid numeric values.')
        return
    if start_time < 0 or duration <= 0 or interval <= 0:
        print('ERROR: Invalid time settings.')
        return
    if start_time + duration > duration_seconds:
        print('ERROR: Requested analysis exceeds video duration.')
        return
    timestamps = np.arange(start_time, start_time + duration, interval)
    if len(timestamps) < 2:
        print('ERROR: At least two sampled frames are required.')
        return
    results = []
    failed_count = 0
    print('\n========== SEQUENCE ANALYSIS ==========')
    print('Sampled frames:', len(timestamps))
    print('Sampling interval:', interval, 'seconds')
    for index in range(len(timestamps) - 1):
        time1 = float(timestamps[index])
        time2 = float(timestamps[index + 1])
        frame1 = camera_motion_compensation__read_frame_at(cap, time1, fps)
        frame2 = camera_motion_compensation__read_frame_at(cap, time2, fps)
        print('\nComparing:', round(time1, 2), 'seconds ->', round(time2, 2), 'seconds')
        if frame1 is None or frame2 is None:
            print('FAILED: Could not read frames.')
            failed_count += 1
            continue
        result = camera_motion_compensation__estimate_camera_motion(frame1, frame2)
        if result['status'] != 'SUCCESS':
            print('FAILED:', result.get('reason', 'Unknown error.'))
            failed_count += 1
            continue
        result['start_time'] = time1
        result['end_time'] = time2
        results.append(result)
        print('Inliers:', result['inlier_count'], '| Inlier ratio:', round(result['inlier_ratio'], 3), '| Rotation:', round(result['rotation'], 2), 'degrees')
        image_name = 'sequence_' + str(index + 1).zfill(3) + '.jpg'
        image_path = os.path.join(output_folder, image_name)
        if not camera_motion_compensation__create_visualization(frame2, result, image_path):
            print('WARNING: Could not save visualization.')
    print('\n========== SEQUENCE SUMMARY ==========')
    print('Successful comparisons:', len(results))
    print('Failed comparisons:', failed_count)
    if not results:
        print('No reliable camera transformations were estimated.')
        return
    camera_motion_compensation__calculate_stats([r['translation_x'] for r in results], 'Horizontal camera translation')
    camera_motion_compensation__calculate_stats([r['translation_y'] for r in results], 'Vertical camera translation')
    camera_motion_compensation__calculate_stats([r['rotation'] for r in results], 'Camera rotation')
    camera_motion_compensation__calculate_stats([r['scale'] for r in results], 'Estimated camera scale')
    camera_motion_compensation__calculate_stats([r['inlier_ratio'] for r in results], 'RANSAC inlier ratio')
    camera_motion_compensation__calculate_stats([np.mean(r['residual_displacements'][r['inliers']]) for r in results], 'Average inlier residual movement')
    csv_path = os.path.join(output_folder, 'camera_motion_sequence_summary.csv')
    try:
        with open(csv_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['Start Time', 'End Time', 'Tracked Points', 'Inliers', 'Outliers', 'Inlier Ratio', 'Translation X', 'Translation Y', 'Rotation Degrees', 'Scale', 'Average Inlier Residual', 'Average Outlier Residual'])
            for result in results:
                inlier_residuals = result['residual_displacements'][result['inliers']]
                outlier_residuals = result['residual_displacements'][result['outliers']]
                writer.writerow([result['start_time'], result['end_time'], result['tracked'], result['inlier_count'], result['outlier_count'], result['inlier_ratio'], result['translation_x'], result['translation_y'], result['rotation'], result['scale'], float(np.mean(inlier_residuals)), float(np.mean(outlier_residuals)) if len(outlier_residuals) > 0 else ''])
        print('\nCSV summary saved:', csv_path)
    except OSError as error:
        print('\nERROR: Could not save CSV:', error)
    print('\nVisualizations saved in:', output_folder)

def camera_motion_compensation__main():
    print('========== TRUSTVAULT CAMERA MOTION ANALYSIS ==========')
    video_path = input('Enter video path: ').strip().strip('"')
    if not os.path.isfile(video_path):
        print('ERROR: Video file not found.')
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Could not open video.')
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 0:
        print('ERROR: Invalid video information.')
        cap.release()
        return
    duration_seconds = total_frames / fps
    print('\nVideo duration:', round(duration_seconds, 2), 'seconds')
    print('Video FPS:', round(fps, 2))
    print('\nSelect analysis mode:')
    print('1. Single timestamp analysis')
    print('2. Multi-frame sequence analysis')
    mode = input('Enter choice (1 or 2): ').strip()
    output_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'camera_motion_results_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(output_folder, exist_ok=True)
    if mode == '1':
        camera_motion_compensation__run_single_timestamp(cap, fps, output_folder)
    elif mode == '2':
        camera_motion_compensation__run_sequence(cap, fps, duration_seconds, output_folder)
    else:
        print('ERROR: Invalid choice.')
    cap.release()
    print('\nNOTE:')
    print('RANSAC inliers represent points consistent with the estimated')
    print('dominant transformation. Outliers are not automatically objects.')
    print('Lighting changes and camera movement can affect tracking.')
    print('This affine model is an estimate, not perfect camera compensation.')
    print('These results do not prove shared activity or video authenticity.')
    print('\n========================================================')

# --- Consolidated from temporal_motion_consistency.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os

def temporal_motion_consistency__analyze_frame_pair(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    points1 = cv2.goodFeaturesToTrack(gray1, maxCorners=500, qualityLevel=0.01, minDistance=7, blockSize=7)
    if points1 is None or len(points1) < 3:
        return None
    points2, status, error = cv2.calcOpticalFlowPyrLK(gray1, gray2, points1, None)
    if points2 is None or status is None:
        return None
    good_old = points1[status.flatten() == 1].reshape(-1, 2)
    good_new = points2[status.flatten() == 1].reshape(-1, 2)
    if len(good_old) < 3:
        return None
    matrix, mask = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if matrix is None or mask is None:
        return None
    if not np.all(np.isfinite(matrix)):
        return None
    predicted = cv2.transform(good_old.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    residuals = np.linalg.norm(good_new - predicted, axis=1)
    inliers = mask.flatten() == 1
    outliers = ~inliers
    camera_motion = np.linalg.norm(predicted - good_old, axis=1)
    return {'tracked': len(good_new), 'inliers': int(np.sum(inliers)), 'outliers': int(np.sum(outliers)), 'camera_motion': float(np.mean(camera_motion)), 'all_residual': float(np.mean(residuals)), 'inlier_residual': float(np.mean(residuals[inliers])) if np.any(inliers) else None, 'outlier_residual': float(np.mean(residuals[outliers])) if np.any(outliers) else None}

def temporal_motion_consistency__main():
    print('TRUSTVAULT TEMPORAL MOTION CONSISTENCY')
    video_path = input('Enter video path: ').strip().strip('"')
    if not os.path.exists(video_path):
        print('ERROR: Video file not found.')
        return
    try:
        start_time = float(input('Enter starting timestamp in seconds: '))
    except ValueError:
        print('ERROR: Invalid timestamp.')
        return
    if start_time < 0:
        print('ERROR: Timestamp cannot be negative.')
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Could not open video.')
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        print('ERROR: Invalid video FPS.')
        cap.release()
        return
    start_frame = int(start_time * fps)
    if start_frame + 5 >= total_frames:
        print('ERROR: Not enough frames from this timestamp.')
        cap.release()
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    results = []
    print('\nAnalyzing 5 consecutive frame pairs...')
    for i in range(5):
        success1, frame1 = cap.read()
        success2, frame2 = cap.read()
        if not success1 or not success2:
            print('Could not read pair:', i + 1)
            break
        result = temporal_motion_consistency__analyze_frame_pair(frame1, frame2)
        if result is None:
            print('Pair', i + 1, ': Analysis failed.')
            continue
        result['pair'] = i + 1
        results.append(result)
        print('\n---------- FRAME PAIR', i + 1, '----------')
        print('Tracked features:', result['tracked'])
        print('RANSAC inliers:', result['inliers'])
        print('RANSAC outliers:', result['outliers'])
        print('Estimated camera movement:', round(result['camera_motion'], 2), 'pixels')
        print('Average residual movement:', round(result['all_residual'], 2), 'pixels')
        if result['inlier_residual'] is not None:
            print('Inlier residual:', round(result['inlier_residual'], 2), 'pixels')
        if result['outlier_residual'] is not None:
            print('Outlier residual:', round(result['outlier_residual'], 2), 'pixels')
    cap.release()
    print('\n========== TEMPORAL SUMMARY ==========')
    if not results:
        print('No successful frame-pair analyses.')
        return
    print('Successful comparisons:', len(results))
    print('Average camera movement:', round(float(np.mean([r['camera_motion'] for r in results])), 2), 'pixels')
    print('Average residual movement:', round(float(np.mean([r['all_residual'] for r in results])), 2), 'pixels')
    print('Total RANSAC inliers:', sum((r['inliers'] for r in results)))
    print('Total RANSAC outliers:', sum((r['outliers'] for r in results)))
    print('\nNOTE:')
    print('Each frame pair is analyzed independently.')
    print('The same physical feature may be counted repeatedly.')
    print('Outliers do not automatically indicate moving objects.')
    print('Results are experimental, not proof of manipulation.')
    print('======================================')

def main():
    options = {"1": ("optical-flow feature tracking", motion_feature_tracking__main),
               "2": ("forward-backward track validation", forward_backward_tracking_validation__main),
               "3": ("camera-motion compensation", camera_motion_compensation__main),
               "4": ("temporal motion consistency", temporal_motion_consistency__main)}
    for key, (label, _) in options.items(): print(f"{key}) {label}")
    choice = input("Choose analysis: ").strip()
    if choice in options: return options[choice][1]()
    print("Unknown mode.")

if __name__ == "__main__": main()

track_motion_features = motion_feature_tracking__track_features
estimate_camera_motion = camera_motion_compensation__estimate_camera_motion
analyze_temporal_motion = temporal_motion_consistency__analyze_frame_pair
