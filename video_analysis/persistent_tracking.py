"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from persistent_feature_tracking.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os

def persistent_feature_tracking__main():
    print('TRUSTVAULT PERSISTENT FEATURE TRACKING')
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
        print('ERROR: Not enough starting features.')
        cap.release()
        return
    points = points.reshape(-1, 2)
    track_ids = np.arange(len(points))
    cumulative_residual = np.zeros(len(points))
    print('\nInitial features detected:', len(points))
    print('Tracking the same features across 5 transitions...')
    final_mask = None
    final_predicted = None
    final_current = None
    final_frame = None
    successful_pairs = 0
    for pair_number in range(1, 6):
        success, current_frame = cap.read()
        if not success:
            print('Could not read next frame.')
            break
        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        new_points, status, error = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, points.reshape(-1, 1, 2), None)
        if new_points is None or status is None:
            print('Tracking failed at pair:', pair_number)
            break
        valid = status.flatten() == 1
        old_valid = points[valid]
        new_valid = new_points.reshape(-1, 2)[valid]
        ids_valid = track_ids[valid]
        cumulative_valid = cumulative_residual[valid]
        if len(old_valid) < 3:
            print('Not enough tracked points at pair:', pair_number)
            break
        matrix, mask = cv2.estimateAffinePartial2D(old_valid, new_valid, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if matrix is None or mask is None:
            print('Camera estimation failed at pair:', pair_number)
            break
        if not np.all(np.isfinite(matrix)):
            print('Invalid transformation at pair:', pair_number)
            break
        predicted = cv2.transform(old_valid.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        residuals = new_valid - predicted
        residual_magnitudes = np.linalg.norm(residuals, axis=1)
        camera_magnitudes = np.linalg.norm(predicted - old_valid, axis=1)
        inliers = mask.flatten() == 1
        outliers = ~inliers
        cumulative_valid += residual_magnitudes
        successful_pairs += 1
        print('\n---------- PAIR', pair_number, '----------')
        print('Surviving original tracks:', len(new_valid))
        print('RANSAC inliers:', int(np.sum(inliers)))
        print('RANSAC outliers:', int(np.sum(outliers)))
        print('Average camera displacement:', round(float(np.mean(camera_magnitudes)), 2), 'pixels')
        print('Average residual movement:', round(float(np.mean(residual_magnitudes)), 2), 'pixels')
        print('Average accumulated residual:', round(float(np.mean(cumulative_valid)), 2), 'pixels')
        points = new_valid
        track_ids = ids_valid
        cumulative_residual = cumulative_valid
        previous_gray = current_gray
        final_mask = inliers.copy()
        final_predicted = predicted.copy()
        final_current = new_valid.copy()
        final_frame = current_frame.copy()
    cap.release()
    print('\n========== TRAJECTORY SUMMARY ==========')
    print('Successful frame transitions:', successful_pairs)
    print('Original features:', len(cumulative_residual))
    print('Surviving tracks:', len(track_ids))
    if len(cumulative_residual) > 0:
        print('Average accumulated residual:', round(float(np.mean(cumulative_residual)), 2), 'pixels')
        print('Maximum accumulated residual:', round(float(np.max(cumulative_residual)), 2), 'pixels')
    if successful_pairs > 0:
        output = final_frame.copy()
        for predicted_point, current_point, is_inlier in zip(final_predicted, final_current, final_mask):
            x, y = np.round(current_point).astype(int)
            px, py = np.round(predicted_point).astype(int)
            if is_inlier:
                cv2.circle(output, (x, y), 3, (0, 255, 0), -1)
            else:
                cv2.circle(output, (x, y), 5, (0, 165, 255), 2)
            cv2.arrowedLine(output, (px, py), (x, y), (0, 0, 255), 2, tipLength=0.3)
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'persistent_feature_tracking.jpg')
        if cv2.imwrite(output_path, output):
            print('\nVisualization saved:', output_path)
        else:
            print('\nERROR: Could not save visualization.')
    print('\nNOTE:')
    print('The same original features are tracked across frames.')
    print('Lost tracks are excluded from later comparisons.')
    print('Accumulated residual is the sum of per-frame')
    print('residual magnitudes for each surviving track.')
    print('It is not a physical distance or proof of object motion.')
    print('RANSAC outliers are not automatically moving objects.')
    print('==========================================')

# --- Consolidated from persistent_residual_analysis.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os
persistent_residual_analysis__FB_ERROR_THRESHOLD = 1.5
persistent_residual_analysis__RESIDUAL_THRESHOLD = 1.5
persistent_residual_analysis__NUMBER_OF_TRANSITIONS = 5

def persistent_residual_analysis__main():
    print('TRUSTVAULT PERSISTENT RESIDUAL ANALYSIS')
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
    if start_frame + persistent_residual_analysis__NUMBER_OF_TRANSITIONS >= total_frames:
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
    residual_sum = np.zeros(len(points))
    residual_max = np.zeros(len(points))
    high_residual_count = np.zeros(len(points), dtype=int)
    observation_count = np.zeros(len(points), dtype=int)
    successful_pairs = 0
    final_frame = None
    final_points = None
    print('\nInitial features detected:', len(points))
    print('Forward-backward threshold:', persistent_residual_analysis__FB_ERROR_THRESHOLD, 'pixels')
    print('Elevated residual threshold:', persistent_residual_analysis__RESIDUAL_THRESHOLD, 'pixels')
    print('Analyzing', persistent_residual_analysis__NUMBER_OF_TRANSITIONS, 'transitions...')
    for pair_number in range(1, persistent_residual_analysis__NUMBER_OF_TRANSITIONS + 1):
        success, current_frame = cap.read()
        if not success:
            print('Could not read next frame.')
            break
        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        forward_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, points.reshape(-1, 1, 2), None)
        if forward_points is None or forward_status is None:
            print('Forward tracking failed.')
            break
        forward_points = forward_points.reshape(-1, 2)
        backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, forward_points.reshape(-1, 1, 2), None)
        if backward_points is None or backward_status is None:
            print('Backward tracking failed.')
            break
        backward_points = backward_points.reshape(-1, 2)
        forward_ok = forward_status.flatten() == 1
        backward_ok = backward_status.flatten() == 1
        fb_errors = np.linalg.norm(points - backward_points, axis=1)
        height, width = current_gray.shape
        inside_frame = (forward_points[:, 0] >= 0) & (forward_points[:, 0] < width) & (forward_points[:, 1] >= 0) & (forward_points[:, 1] < height)
        valid = forward_ok & backward_ok & inside_frame & np.isfinite(fb_errors) & (fb_errors <= persistent_residual_analysis__FB_ERROR_THRESHOLD)
        old_valid = points[valid]
        new_valid = forward_points[valid]
        valid_ids = track_ids[valid]
        valid_sum = residual_sum[valid]
        valid_max = residual_max[valid]
        valid_high_count = high_residual_count[valid]
        valid_observations = observation_count[valid]
        print('\n---------- FRAME PAIR', pair_number, '----------')
        print('Input tracks:', len(points))
        print('Validated tracks:', len(new_valid))
        print('Rejected tracks:', int(np.sum(~valid)))
        if len(old_valid) < 3:
            print('Not enough validated points for camera estimation.')
            break
        matrix, mask = cv2.estimateAffinePartial2D(old_valid, new_valid, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if matrix is None or mask is None:
            print('Camera transformation estimation failed.')
            break
        if not np.all(np.isfinite(matrix)):
            print('Invalid camera transformation.')
            break
        predicted = cv2.transform(old_valid.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        residuals = np.linalg.norm(new_valid - predicted, axis=1)
        inliers = mask.flatten() == 1
        outliers = ~inliers
        valid_sum += residuals
        valid_max = np.maximum(valid_max, residuals)
        valid_high_count += (residuals > persistent_residual_analysis__RESIDUAL_THRESHOLD).astype(int)
        valid_observations += 1
        successful_pairs += 1
        print('RANSAC inliers:', int(np.sum(inliers)))
        print('RANSAC outliers:', int(np.sum(outliers)))
        print('Average residual:', round(float(np.mean(residuals)), 3), 'pixels')
        print('Tracks with elevated residual:', int(np.sum(residuals > persistent_residual_analysis__RESIDUAL_THRESHOLD)))
        points = new_valid
        track_ids = valid_ids
        residual_sum = valid_sum
        residual_max = valid_max
        high_residual_count = valid_high_count
        observation_count = valid_observations
        previous_gray = current_gray
        final_frame = current_frame.copy()
        final_points = new_valid.copy()
    cap.release()
    print('\n========== PERSISTENT RESIDUAL SUMMARY ==========')
    print('Successful transitions:', successful_pairs)
    print('Remaining original tracks:', len(track_ids))
    if successful_pairs == 0 or len(track_ids) == 0:
        print('No usable trajectory results.')
        return
    average_residual = residual_sum / np.maximum(observation_count, 1)
    print('Average residual across tracks:', round(float(np.mean(average_residual)), 3), 'pixels')
    print('Maximum individual residual:', round(float(np.max(residual_max)), 3), 'pixels')
    print('Tracks with elevated residual in 2 or more transitions:', int(np.sum(high_residual_count >= 2)))
    order = np.lexsort((-average_residual, -high_residual_count))
    print('\n---------- TOP 10 TRACKS ----------')
    print('Track ID | Observations | Elevated Count | Average Residual | Maximum Residual')
    for index in order[:10]:
        print(f'{track_ids[index]:8d} | {observation_count[index]:12d} | {high_residual_count[index]:14d} | {average_residual[index]:16.3f} | {residual_max[index]:15.3f}')
    output = final_frame.copy()
    for point, high_count in zip(final_points, high_residual_count):
        x, y = np.round(point).astype(int)
        if high_count >= 2:
            color = (255, 0, 255)
        elif high_count == 1:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)
        cv2.circle(output, (x, y), 4, color, 2)
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'persistent_residual_analysis.jpg')
    if cv2.imwrite(output_path, output):
        print('\nVisualization saved:', output_path)
    else:
        print('\nERROR: Could not save visualization.')
    print('\nVISUALIZATION LEGEND:')
    print('Green = No elevated residual observations')
    print('Orange = Elevated residual in one transition')
    print('Magenta = Elevated residual in two or more transitions')
    print('\nNOTE:')
    print('The same surviving tracks are analyzed over time.')
    print('Residual threshold is an experimental setting.')
    print('Repeated residuals do not prove object movement.')
    print('Results are not proof of video manipulation.')
    print('=================================================')

def main():
    options = {"1": ("persistent feature IDs", persistent_feature_tracking__main),
               "2": ("persistent residual history", persistent_residual_analysis__main)}
    for key, (label, _) in options.items(): print(f"{key}) {label}")
    choice = input("Choose analysis: ").strip()
    if choice in options: return options[choice][1]()
    print("Unknown mode.")

if __name__ == "__main__": main()

run_persistent_feature_tracking = persistent_feature_tracking__main
run_persistent_residual_analysis = persistent_residual_analysis__main
