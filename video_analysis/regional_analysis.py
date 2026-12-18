"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from regional_residual_analysis.py; symbols keep a source prefix. ---
import os
import csv
from datetime import datetime
import cv2
import numpy as np
regional_residual_analysis__GRID_ROWS = 3
regional_residual_analysis__GRID_COLS = 3
regional_residual_analysis__MAXIMUM_FEATURES = 500
regional_residual_analysis__MINIMUM_VALID_TRACKS = 8
regional_residual_analysis__MINIMUM_RANSAC_INLIERS = 6
regional_residual_analysis__FB_ERROR_THRESHOLD = 1.5
regional_residual_analysis__RESIDUAL_THRESHOLD = 1.5
regional_residual_analysis__RANSAC_THRESHOLD = 3.0
regional_residual_analysis__FEATURE_QUALITY = 0.01
regional_residual_analysis__FEATURE_MIN_DISTANCE = 7
regional_residual_analysis__FEATURE_BLOCK_SIZE = 7
regional_residual_analysis__FEATURE_REPLENISH_DISTANCE = 10
regional_residual_analysis__HIGH_MINIMUM_UNIQUE_TRACKS = 30
regional_residual_analysis__MODERATE_MINIMUM_UNIQUE_TRACKS = 10
regional_residual_analysis__HIGH_MINIMUM_TRANSITION_COVERAGE = 0.7
regional_residual_analysis__MODERATE_MINIMUM_TRANSITION_COVERAGE = 0.4
regional_residual_analysis__HIGH_MINIMUM_INLIER_RATIO = 0.7
regional_residual_analysis__MODERATE_MINIMUM_INLIER_RATIO = 0.4
regional_residual_analysis__REGION_NAMES = [['Upper Left', 'Upper Centre', 'Upper Right'], ['Middle Left', 'Centre', 'Middle Right'], ['Lower Left', 'Lower Centre', 'Lower Right']]

def regional_residual_analysis__get_region(x, y, width, height):
    col = min(max(int(x * regional_residual_analysis__GRID_COLS / width), 0), regional_residual_analysis__GRID_COLS - 1)
    row = min(max(int(y * regional_residual_analysis__GRID_ROWS / height), 0), regional_residual_analysis__GRID_ROWS - 1)
    return (row, col, regional_residual_analysis__REGION_NAMES[row][col])

def regional_residual_analysis__create_region_data():
    data = {}
    for row in range(regional_residual_analysis__GRID_ROWS):
        for col in range(regional_residual_analysis__GRID_COLS):
            data[row, col] = {'name': regional_residual_analysis__REGION_NAMES[row][col], 'track_observations': 0, 'inlier_observations': 0, 'elevated_observations': 0, 'residual_sum': 0.0, 'brightness_absolute_sum': 0.0, 'brightness_signed_sum': 0.0, 'brightness_samples': 0, 'tracks': set(), 'persistent_tracks': set(), 'transitions': set()}
    return data

def regional_residual_analysis__create_transition_region_data():
    data = {}
    for row in range(regional_residual_analysis__GRID_ROWS):
        for col in range(regional_residual_analysis__GRID_COLS):
            data[row, col] = {'name': regional_residual_analysis__REGION_NAMES[row][col], 'track_observations': 0, 'inlier_observations': 0, 'elevated_observations': 0, 'residual_sum': 0.0, 'tracks': set(), 'repeated_tracks': set()}
    return data

def regional_residual_analysis__calculate_brightness_changes(previous_gray, current_gray):
    difference = cv2.absdiff(previous_gray, current_gray)
    signed_difference = current_gray.astype(np.float32) - previous_gray.astype(np.float32)
    height, width = previous_gray.shape
    results = {}
    for row in range(regional_residual_analysis__GRID_ROWS):
        for col in range(regional_residual_analysis__GRID_COLS):
            x1 = int(col * width / regional_residual_analysis__GRID_COLS)
            x2 = int((col + 1) * width / regional_residual_analysis__GRID_COLS)
            y1 = int(row * height / regional_residual_analysis__GRID_ROWS)
            y2 = int((row + 1) * height / regional_residual_analysis__GRID_ROWS)
            absolute_region = difference[y1:y2, x1:x2]
            signed_region = signed_difference[y1:y2, x1:x2]
            results[row, col] = {'absolute': float(np.mean(absolute_region)), 'signed': float(np.mean(signed_region))}
    return results

def regional_residual_analysis__record_brightness_once_per_region(region_data, brightness_changes, transition_number):
    for key, brightness in brightness_changes.items():
        region = region_data[key]
        region['brightness_absolute_sum'] += brightness['absolute']
        region['brightness_signed_sum'] += brightness['signed']
        region['brightness_samples'] += 1

def regional_residual_analysis__detect_new_features(gray, existing_points):
    remaining = regional_residual_analysis__MAXIMUM_FEATURES - len(existing_points)
    if remaining <= 0:
        return np.empty((0, 2), dtype=np.float32)
    height, width = gray.shape
    mask = np.full((height, width), 255, dtype=np.uint8)
    for point in existing_points:
        x, y = np.round(point).astype(int)
        cv2.circle(mask, (x, y), regional_residual_analysis__FEATURE_REPLENISH_DISTANCE, 0, -1)
    detected = cv2.goodFeaturesToTrack(gray, maxCorners=remaining, qualityLevel=regional_residual_analysis__FEATURE_QUALITY, minDistance=regional_residual_analysis__FEATURE_MIN_DISTANCE, blockSize=regional_residual_analysis__FEATURE_BLOCK_SIZE, mask=mask)
    if detected is None:
        return np.empty((0, 2), dtype=np.float32)
    return detected.reshape(-1, 2)

def regional_residual_analysis__classify_reliability(inlier_ratio, unique_tracks, transition_coverage):
    if unique_tracks >= regional_residual_analysis__HIGH_MINIMUM_UNIQUE_TRACKS and transition_coverage >= regional_residual_analysis__HIGH_MINIMUM_TRANSITION_COVERAGE and (inlier_ratio >= regional_residual_analysis__HIGH_MINIMUM_INLIER_RATIO):
        return 'HIGH'
    if unique_tracks >= regional_residual_analysis__MODERATE_MINIMUM_UNIQUE_TRACKS and transition_coverage >= regional_residual_analysis__MODERATE_MINIMUM_TRANSITION_COVERAGE and (inlier_ratio >= regional_residual_analysis__MODERATE_MINIMUM_INLIER_RATIO):
        return 'MODERATE'
    return 'LOW'

def regional_residual_analysis__create_visualization(frame, points, track_ids, track_history, output_path):
    output = frame.copy()
    height, width = output.shape[:2]
    for point, track_id in zip(points, track_ids):
        x, y = np.round(point).astype(int)
        history = track_history.get(int(track_id), {})
        high_count = history.get('high_count', 0)
        if high_count >= 2:
            color = (255, 0, 255)
        elif high_count == 1:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)
        cv2.circle(output, (x, y), 3, color, -1)
    for row in range(regional_residual_analysis__GRID_ROWS):
        for col in range(regional_residual_analysis__GRID_COLS):
            x1 = int(col * width / regional_residual_analysis__GRID_COLS)
            x2 = int((col + 1) * width / regional_residual_analysis__GRID_COLS)
            y1 = int(row * height / regional_residual_analysis__GRID_ROWS)
            y2 = int((row + 1) * height / regional_residual_analysis__GRID_ROWS)
            cv2.rectangle(output, (x1, y1), (x2, y2), (255, 255, 255), 1)
            x = x1 + 8
            y = y1 + 20
            cv2.putText(output, regional_residual_analysis__REGION_NAMES[row][col], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    if not cv2.imwrite(output_path, output):
        raise RuntimeError('Could not save regional visualization.')

def regional_residual_analysis__create_time_series_rows(transition_data, brightness_changes, pair_number, start_timestamp, end_timestamp):
    rows = []
    for row in range(regional_residual_analysis__GRID_ROWS):
        for col in range(regional_residual_analysis__GRID_COLS):
            key = (row, col)
            region = transition_data[key]
            observations = region['track_observations']
            unique_tracks = len(region['tracks'])
            inlier_observations = region['inlier_observations']
            elevated_observations = region['elevated_observations']
            repeated_tracks = len(region['repeated_tracks'])
            inlier_ratio = inlier_observations / observations if observations > 0 else 0.0
            average_residual = region['residual_sum'] / observations if observations > 0 else 0.0
            brightness = brightness_changes[key]
            reliability = regional_residual_analysis__classify_reliability(inlier_ratio, unique_tracks, 1.0 if observations > 0 else 0.0)
            rows.append({'Transition': pair_number, 'Start Time Seconds': round(start_timestamp, 3), 'End Time Seconds': round(end_timestamp, 3), 'Region': region['name'], 'Track Observations': observations, 'Unique Tracks': unique_tracks, 'Inlier Observations': inlier_observations, 'Elevated Residual Observations': elevated_observations, 'Repeated Elevated Tracks': repeated_tracks, 'RANSAC Inlier Ratio': round(inlier_ratio, 4), 'Average Residual Pixels': round(average_residual, 4), 'Absolute Brightness Difference': round(brightness['absolute'], 4), 'Signed Brightness Difference': round(brightness['signed'], 4), 'Tracking Reliability': reliability})
    return rows

def regional_residual_analysis__main():
    print('\n========== TRUSTVAULT REGIONAL ANALYSIS ==========')
    video_path = input('Enter video path: ').strip().strip('"')
    if not os.path.isfile(video_path):
        print('ERROR: Video file not found.')
        return
    try:
        start_time = float(input('Enter starting timestamp in seconds: '))
        duration = float(input('Enter analysis duration in seconds: '))
        interval = float(input('Enter sampling interval in seconds: '))
    except ValueError:
        print('ERROR: Enter valid numeric values.')
        return
    if not np.isfinite(start_time) or not np.isfinite(duration) or (not np.isfinite(interval)) or (start_time < 0) or (duration <= 0) or (interval <= 0):
        print('ERROR: Invalid time settings.')
        return
    if duration < interval:
        print('ERROR: Duration must be at least one sampling interval.')
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Could not open video.')
        return
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            print('ERROR: Invalid video FPS.')
            return
        video_duration = total_frames / fps
        end_time = start_time + duration
        if end_time > video_duration:
            print('ERROR: Requested analysis exceeds video duration.')
            print('Video duration:', round(video_duration, 2), 'seconds')
            return
        number_of_transitions = int(duration // interval)
        if number_of_transitions < 1:
            print('ERROR: No transitions to analyse.')
            return
        cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
        success, previous_frame = cap.read()
        if not success:
            print('ERROR: Could not read starting frame.')
            return
        previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
        height, width = previous_gray.shape
        points = cv2.goodFeaturesToTrack(previous_gray, maxCorners=regional_residual_analysis__MAXIMUM_FEATURES, qualityLevel=regional_residual_analysis__FEATURE_QUALITY, minDistance=regional_residual_analysis__FEATURE_MIN_DISTANCE, blockSize=regional_residual_analysis__FEATURE_BLOCK_SIZE)
        if points is None:
            print('ERROR: No initial features detected.')
            return
        points = points.reshape(-1, 2)
        if len(points) < regional_residual_analysis__MINIMUM_VALID_TRACKS:
            print('ERROR: Not enough initial features.')
            return
        next_track_id = len(points)
        track_ids = np.arange(len(points), dtype=int)
        track_history = {}
        for track_id in track_ids:
            track_history[int(track_id)] = {'observations': 0, 'high_count': 0}
        region_data = regional_residual_analysis__create_region_data()
        successful_pairs = 0
        failed_pairs = 0
        time_series_rows = []
        final_frame = previous_frame.copy()
        final_points = points.copy()
        final_track_ids = track_ids.copy()
        print('\nInitial features:', len(points))
        print('Video duration:', round(video_duration, 2))
        print('Analysis start:', start_time)
        print('Analysis end:', end_time)
        print('Sampling interval:', interval)
        print('Planned transitions:', number_of_transitions)
        for pair_number in range(1, number_of_transitions + 1):
            previous_time = start_time + (pair_number - 1) * interval
            current_time = start_time + pair_number * interval
            cap.set(cv2.CAP_PROP_POS_MSEC, current_time * 1000)
            success, current_frame = cap.read()
            if not success:
                print('\nCould not read frame at', current_time, 'seconds.')
                failed_pairs += 1
                break
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            current_height, current_width = current_gray.shape
            if current_width != width or current_height != height:
                print('ERROR: Frame dimensions changed.')
                failed_pairs += 1
                break
            if len(points) < regional_residual_analysis__MINIMUM_VALID_TRACKS:
                print('\nNot enough tracking points at', current_time, 'seconds.')
                failed_pairs += 1
                break
            forward_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, points.reshape(-1, 1, 2), None)
            if forward_points is None or forward_status is None:
                print('Forward tracking failed.')
                failed_pairs += 1
                break
            forward_points = forward_points.reshape(-1, 2)
            backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, forward_points.reshape(-1, 1, 2), None)
            if backward_points is None or backward_status is None:
                print('Backward tracking failed.')
                failed_pairs += 1
                break
            backward_points = backward_points.reshape(-1, 2)
            forward_ok = forward_status.flatten() == 1
            backward_ok = backward_status.flatten() == 1
            fb_errors = np.linalg.norm(points - backward_points, axis=1)
            inside_frame = (forward_points[:, 0] >= 0) & (forward_points[:, 0] < width) & (forward_points[:, 1] >= 0) & (forward_points[:, 1] < height)
            valid = forward_ok & backward_ok & inside_frame & np.isfinite(fb_errors) & (fb_errors <= regional_residual_analysis__FB_ERROR_THRESHOLD)
            old_valid = points[valid]
            new_valid = forward_points[valid]
            valid_ids = track_ids[valid]
            print('\n---------- TRANSITION', pair_number, '----------')
            print('Time:', round(previous_time, 2), 'to', round(current_time, 2), 'seconds')
            print('Input tracks:', len(points))
            print('Validated tracks:', len(new_valid))
            print('Rejected tracks:', int(np.sum(~valid)))
            if len(new_valid) < regional_residual_analysis__MINIMUM_VALID_TRACKS:
                print('Not enough validated tracks.')
                failed_pairs += 1
                break
            matrix, mask = cv2.estimateAffinePartial2D(old_valid, new_valid, method=cv2.RANSAC, ransacReprojThreshold=regional_residual_analysis__RANSAC_THRESHOLD)
            if matrix is None or mask is None:
                print('Camera transformation estimation failed.')
                failed_pairs += 1
                break
            if not np.all(np.isfinite(matrix)):
                print('Invalid camera transformation.')
                failed_pairs += 1
                break
            inlier_mask = mask.flatten().astype(bool)
            inlier_count = int(np.sum(inlier_mask))
            if inlier_count < regional_residual_analysis__MINIMUM_RANSAC_INLIERS:
                print('Not enough RANSAC inliers.')
                failed_pairs += 1
                break
            predicted = cv2.transform(old_valid.reshape(-1, 1, 2), matrix).reshape(-1, 2)
            residuals = np.linalg.norm(new_valid - predicted, axis=1)
            if not np.all(np.isfinite(residuals)):
                print('Invalid residual values.')
                failed_pairs += 1
                break
            inlier_ratio = inlier_count / len(new_valid)
            brightness_changes = regional_residual_analysis__calculate_brightness_changes(previous_gray, current_gray)
            regional_residual_analysis__record_brightness_once_per_region(region_data, brightness_changes, pair_number)
            transition_data = regional_residual_analysis__create_transition_region_data()
            elevated_count = 0
            for index, point in enumerate(new_valid):
                track_id = int(valid_ids[index])
                residual = float(residuals[index])
                is_inlier = bool(inlier_mask[index])
                row, col, _ = regional_residual_analysis__get_region(point[0], point[1], width, height)
                key = (row, col)
                region = region_data[key]
                transition_region = transition_data[key]
                history = track_history[track_id]
                history['observations'] += 1
                region['track_observations'] += 1
                region['residual_sum'] += residual
                region['tracks'].add(track_id)
                region['transitions'].add(pair_number)
                transition_region['track_observations'] += 1
                transition_region['residual_sum'] += residual
                transition_region['tracks'].add(track_id)
                if is_inlier:
                    region['inlier_observations'] += 1
                    transition_region['inlier_observations'] += 1
                if residual > regional_residual_analysis__RESIDUAL_THRESHOLD:
                    history['high_count'] += 1
                    region['elevated_observations'] += 1
                    transition_region['elevated_observations'] += 1
                    elevated_count += 1
                    if history['high_count'] >= 2:
                        region['persistent_tracks'].add(track_id)
                        transition_region['repeated_tracks'].add(track_id)
            time_series_rows.extend(regional_residual_analysis__create_time_series_rows(transition_data, brightness_changes, pair_number, previous_time, current_time))
            successful_pairs += 1
            print('RANSAC inliers:', inlier_count)
            print('Inlier ratio:', round(inlier_ratio, 3))
            print('Average residual:', round(float(np.mean(residuals)), 3), 'pixels')
            print('Elevated residual observations:', elevated_count)
            points = new_valid.copy()
            track_ids = valid_ids.copy()
            new_features = regional_residual_analysis__detect_new_features(current_gray, points)
            if len(new_features) > 0:
                new_ids = np.arange(next_track_id, next_track_id + len(new_features), dtype=int)
                for track_id in new_ids:
                    track_history[int(track_id)] = {'observations': 0, 'high_count': 0}
                next_track_id += len(new_features)
                points = np.vstack((points, new_features))
                track_ids = np.concatenate((track_ids, new_ids))
            print('New features added:', len(new_features))
            print('Tracks for next transition:', len(points))
            previous_gray = current_gray
            final_frame = current_frame.copy()
            final_points = points.copy()
            final_track_ids = track_ids.copy()
        if successful_pairs == 0:
            print('\nNo usable analysis results.')
            return
        output_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'regional_sequence_results_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        os.makedirs(output_folder, exist_ok=True)
        summary_csv_path = os.path.join(output_folder, 'regional_sequence_summary.csv')
        time_series_csv_path = os.path.join(output_folder, 'regional_time_series.csv')
        image_path = os.path.join(output_folder, 'regional_sequence_visualization.jpg')
        print('\n========== REGIONAL RESULTS ==========')
        print('Successful transitions:', successful_pairs)
        print('Failed transitions:', failed_pairs)
        print('\nRegion | Observations | Unique Tracks | Repeated Tracks | Inlier Ratio | Transition Coverage | Avg Residual | Brightness Difference | Reliability')
        csv_rows = []
        for row in range(regional_residual_analysis__GRID_ROWS):
            for col in range(regional_residual_analysis__GRID_COLS):
                region = region_data[row, col]
                observations = region['track_observations']
                inlier_observations = region['inlier_observations']
                inlier_ratio = inlier_observations / observations if observations > 0 else 0.0
                average_residual = region['residual_sum'] / observations if observations > 0 else 0.0
                brightness_samples = region['brightness_samples']
                average_absolute_brightness = region['brightness_absolute_sum'] / brightness_samples if brightness_samples > 0 else 0.0
                average_signed_brightness = region['brightness_signed_sum'] / brightness_samples if brightness_samples > 0 else 0.0
                unique_tracks = len(region['tracks'])
                persistent_tracks = len(region['persistent_tracks'])
                transitions_observed = len(region['transitions'])
                transition_coverage = transitions_observed / successful_pairs if successful_pairs > 0 else 0.0
                reliability = regional_residual_analysis__classify_reliability(inlier_ratio, unique_tracks, transition_coverage)
                print(f"{region['name']:15s} | {observations:12d} | {unique_tracks:13d} | {persistent_tracks:15d} | {inlier_ratio:11.3f} | {transition_coverage:19.3f} | {average_residual:12.3f} | {average_absolute_brightness:22.3f} | {reliability}")
                csv_rows.append({'Region': region['name'], 'Track Observations': observations, 'Unique Tracks': unique_tracks, 'Repeated Elevated Tracks': persistent_tracks, 'Elevated Residual Observations': region['elevated_observations'], 'RANSAC Inlier Ratio': round(inlier_ratio, 4), 'Transitions Observed': transitions_observed, 'Transition Coverage': round(transition_coverage, 4), 'Average Residual Pixels': round(average_residual, 4), 'Brightness Samples': brightness_samples, 'Average Absolute Brightness Difference': round(average_absolute_brightness, 4), 'Average Signed Brightness Difference': round(average_signed_brightness, 4), 'Reliability': reliability})
        with open(summary_csv_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        if time_series_rows:
            with open(time_series_csv_path, 'w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=list(time_series_rows[0].keys()))
                writer.writeheader()
                writer.writerows(time_series_rows)
        regional_residual_analysis__create_visualization(final_frame, final_points, final_track_ids, track_history, image_path)
        print('\n========== OUTPUT FILES ==========')
        print('Results folder:', output_folder)
        print('Summary CSV:', summary_csv_path)
        print('Time-series CSV:', time_series_csv_path)
        print('Time-series rows:', len(time_series_rows))
        print('Visualization:', image_path)
        print('\nVISUALIZATION LEGEND:')
        print('Green = No repeated elevated residual')
        print('Orange = Elevated residual in one transition')
        print('Magenta = Elevated residual in 2 or more transitions')
        print('White lines = Nine image regions')
        print('\nRELIABILITY LEGEND:')
        print('HIGH = Strong track count, coverage and inlier ratio')
        print('MODERATE = Acceptable but limited tracking support')
        print('LOW = Insufficient tracking support')
        print('\nIMPORTANT NOTES:')
        print('1. Brightness is measured once per region per successful transition.')
        print('2. Absolute brightness difference measures change magnitude.')
        print('3. Signed brightness difference indicates average brightening or darkening.')
        print('4. Brightness changes do not prove their cause.')
        print('5. Elevated residuals do not automatically identify moving objects.')
        print('6. Reliability describes tracking support, not event authenticity.')
        print("7. Regions use each video's own image coordinates.")
        print('8. Time-series rows describe image regions, not matched physical locations.')
        print('9. Results do not prove shared activity or manipulation.')
        print('\n===================================')
    finally:
        cap.release()

# --- Consolidated from region_wise_analysis.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os
region_wise_analysis__RATIO_THRESHOLD = 0.7
region_wise_analysis__RANSAC_THRESHOLD = 5.0

def region_wise_analysis__extract_frame(video_path, timestamp):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Cannot open video:', video_path)
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success, frame = cap.read()
    cap.release()
    if not success:
        print('ERROR: Cannot read frame.')
        return None
    return frame

def region_wise_analysis__get_region(y, height):
    position = y / height
    if position < 0.35:
        return 'UPPER'
    elif position < 0.65:
        return 'MIDDLE'
    else:
        return 'LOWER'

def region_wise_analysis__analyze_frames(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=2000)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None:
        print('Not enough features detected.')
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in pairs:
        if len(pair) == 2:
            m, n = pair
            if m.distance < region_wise_analysis__RATIO_THRESHOLD * n.distance:
                good_matches.append(m)
    if len(good_matches) < 4:
        print('Not enough good matches for RANSAC.')
        return None
    points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    matrix, mask = cv2.findHomography(points1, points2, cv2.RANSAC, region_wise_analysis__RANSAC_THRESHOLD)
    if matrix is None or mask is None:
        print('RANSAC could not estimate a transformation.')
        return None
    inlier_matches = [match for match, is_inlier in zip(good_matches, mask.ravel()) if is_inlier]
    return (kp1, kp2, good_matches, inlier_matches)

def region_wise_analysis__count_regions(keypoints, matches, is_first, frame_height):
    counts = {'UPPER': 0, 'MIDDLE': 0, 'LOWER': 0}
    for match in matches:
        if is_first:
            y = keypoints[match.queryIdx].pt[1]
        else:
            y = keypoints[match.trainIdx].pt[1]
        region = region_wise_analysis__get_region(y, frame_height)
        counts[region] += 1
    return counts

def region_wise_analysis__print_region_results(title, counts, total):
    print('\n' + title)
    for region, count in counts.items():
        percentage = count / total * 100 if total else 0
        print(region, ':', count, 'matches (', round(percentage, 2), '% )')

def region_wise_analysis__main():
    print('TRUSTVAULT REGION-WISE FEATURE ANALYSIS')
    video1 = input('Enter first video path: ').strip().strip('"')
    video2 = input('Enter second video path: ').strip().strip('"')
    time1 = float(input('Enter first video timestamp: '))
    time2 = float(input('Enter second video timestamp: '))
    frame1 = region_wise_analysis__extract_frame(video1, time1)
    frame2 = region_wise_analysis__extract_frame(video2, time2)
    if frame1 is None or frame2 is None:
        return
    result = region_wise_analysis__analyze_frames(frame1, frame2)
    if result is None:
        return
    kp1, kp2, good_matches, inlier_matches = result
    height1 = frame1.shape[0]
    height2 = frame2.shape[0]
    counts1 = region_wise_analysis__count_regions(kp1, inlier_matches, True, height1)
    counts2 = region_wise_analysis__count_regions(kp2, inlier_matches, False, height2)
    print('\n========== REGION-WISE RESULTS ==========')
    print('Good matches:', len(good_matches))
    print('RANSAC inliers:', len(inlier_matches))
    print('RANSAC outliers:', len(good_matches) - len(inlier_matches))
    region_wise_analysis__print_region_results('VIDEO 1 REGION DISTRIBUTION', counts1, len(inlier_matches))
    region_wise_analysis__print_region_results('VIDEO 2 REGION DISTRIBUTION', counts2, len(inlier_matches))
    output = cv2.drawMatches(frame1, kp1, frame2, kp2, inlier_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    output_path = os.path.join('video_analysis', 'region_wise_matches.jpg')
    cv2.imwrite(output_path, output)
    print('\nVisualization saved:', os.path.abspath(output_path))
    print('\nNOTE:')
    print('Regions describe feature locations only.')
    print('They do not identify fixed or moving objects.')
    print('They do not prove authenticity or event identity.')
    print('==========================================')

# --- Consolidated from temporal_region_consistency.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os
temporal_region_consistency__RATIO_THRESHOLD = 0.7
temporal_region_consistency__RANSAC_THRESHOLD = 5.0
temporal_region_consistency__REGIONS = ['UPPER', 'MIDDLE', 'LOWER']

def temporal_region_consistency__extract_frame(video_path, timestamp):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('ERROR: Cannot open video:', video_path)
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success, frame = cap.read()
    cap.release()
    if not success:
        print('ERROR: Cannot read frame at', timestamp)
        return None
    return frame

def temporal_region_consistency__get_region(y, height):
    position = y / height
    if position < 0.35:
        return 'UPPER'
    elif position < 0.65:
        return 'MIDDLE'
    return 'LOWER'

def temporal_region_consistency__compare_frames(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=2000)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in pairs:
        if len(pair) == 2:
            m, n = pair
            if m.distance < temporal_region_consistency__RATIO_THRESHOLD * n.distance:
                good_matches.append(m)
    if len(good_matches) < 4:
        return {'good': len(good_matches), 'inliers': 0, 'regions1': {r: 0 for r in temporal_region_consistency__REGIONS}, 'regions2': {r: 0 for r in temporal_region_consistency__REGIONS}}
    points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    matrix, mask = cv2.findHomography(points1, points2, cv2.RANSAC, temporal_region_consistency__RANSAC_THRESHOLD)
    regions1 = {r: 0 for r in temporal_region_consistency__REGIONS}
    regions2 = {r: 0 for r in temporal_region_consistency__REGIONS}
    if matrix is None or mask is None:
        return {'good': len(good_matches), 'inliers': 0, 'regions1': regions1, 'regions2': regions2}
    inlier_matches = [match for match, is_inlier in zip(good_matches, mask.ravel()) if is_inlier]
    height1 = frame1.shape[0]
    height2 = frame2.shape[0]
    for match in inlier_matches:
        y1 = kp1[match.queryIdx].pt[1]
        y2 = kp2[match.trainIdx].pt[1]
        region1 = temporal_region_consistency__get_region(y1, height1)
        region2 = temporal_region_consistency__get_region(y2, height2)
        regions1[region1] += 1
        regions2[region2] += 1
    return {'good': len(good_matches), 'inliers': len(inlier_matches), 'regions1': regions1, 'regions2': regions2}

def temporal_region_consistency__add_counts(total, current):
    for region in temporal_region_consistency__REGIONS:
        total[region] += current[region]

def temporal_region_consistency__print_distribution(title, counts):
    total = sum(counts.values())
    print('\n' + title)
    for region in temporal_region_consistency__REGIONS:
        count = counts[region]
        percentage = count / total * 100 if total > 0 else 0
        print(region, ':', count, 'matches (', round(percentage, 2), '% )')
    print('Total:', total)

def temporal_region_consistency__main():
    print('TRUSTVAULT TEMPORAL REGION CONSISTENCY')
    video1 = input('Enter first video path: ').strip().strip('"')
    video2 = input('Enter second video path: ').strip().strip('"')
    start1 = float(input('Enter first video starting timestamp: '))
    start2 = float(input('Enter second video starting timestamp: '))
    interval = 2
    number_of_samples = 5
    total1 = {r: 0 for r in temporal_region_consistency__REGIONS}
    total2 = {r: 0 for r in temporal_region_consistency__REGIONS}
    completed = 0
    total_inliers = 0
    print('\n========== FRAME COMPARISONS ==========')
    for i in range(number_of_samples):
        time1 = start1 + i * interval
        time2 = start2 + i * interval
        frame1 = temporal_region_consistency__extract_frame(video1, time1)
        frame2 = temporal_region_consistency__extract_frame(video2, time2)
        if frame1 is None or frame2 is None:
            print('Skipping comparison', i + 1)
            continue
        result = temporal_region_consistency__compare_frames(frame1, frame2)
        if result is None:
            print('Not enough features in comparison', i + 1)
            continue
        print('\nComparison', i + 1)
        print('Video 1 timestamp:', time1)
        print('Video 2 timestamp:', time2)
        print('Good matches:', result['good'])
        print('RANSAC inliers:', result['inliers'])
        print('Video 1 regions:', result['regions1'])
        print('Video 2 regions:', result['regions2'])
        temporal_region_consistency__add_counts(total1, result['regions1'])
        temporal_region_consistency__add_counts(total2, result['regions2'])
        total_inliers += result['inliers']
        completed += 1
    print('\n========== FINAL SUMMARY ==========')
    print('Completed comparisons:', completed)
    print('Total RANSAC inliers:', total_inliers)
    temporal_region_consistency__print_distribution('VIDEO 1 TOTAL REGIONAL DISTRIBUTION', total1)
    temporal_region_consistency__print_distribution('VIDEO 2 TOTAL REGIONAL DISTRIBUTION', total2)
    print('\nNOTE:')
    print('This analysis tracks feature locations across sampled frames.')
    print('It does not identify fixed background objects.')
    print('Repeated matches may refer to the same physical scene features.')
    print('It does not prove authenticity or event identity.')
    print('====================================')

# --- Consolidated from two_video_regional_feature_comparison.py; symbols keep a source prefix. ---
import cv2
import numpy as np
import os
two_video_regional_feature_comparison__GRID_ROWS = 3
two_video_regional_feature_comparison__GRID_COLS = 3
two_video_regional_feature_comparison__NUMBER_OF_COMPARISONS = 5
two_video_regional_feature_comparison__TIME_INTERVAL = 2
two_video_regional_feature_comparison__RATIO_THRESHOLD = 0.7
two_video_regional_feature_comparison__RANSAC_THRESHOLD = 5.0
two_video_regional_feature_comparison__REGION_NAMES = [['Upper Left', 'Upper Centre', 'Upper Right'], ['Middle Left', 'Centre', 'Middle Right'], ['Lower Left', 'Lower Centre', 'Lower Right']]

def two_video_regional_feature_comparison__read_frame(cap, timestamp, fps, total_frames):
    frame_number = int(timestamp * fps)
    if frame_number < 0 or frame_number >= total_frames:
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()
    if not success:
        return None
    return frame

def two_video_regional_feature_comparison__get_region(x, y, width, height):
    col = min(int(x * two_video_regional_feature_comparison__GRID_COLS / width), two_video_regional_feature_comparison__GRID_COLS - 1)
    row = min(int(y * two_video_regional_feature_comparison__GRID_ROWS / height), two_video_regional_feature_comparison__GRID_ROWS - 1)
    return (row, col)

def two_video_regional_feature_comparison__create_region_grid(frame):
    output = frame.copy()
    height, width = output.shape[:2]
    cell_width = width / two_video_regional_feature_comparison__GRID_COLS
    cell_height = height / two_video_regional_feature_comparison__GRID_ROWS
    for col in range(1, two_video_regional_feature_comparison__GRID_COLS):
        x = int(col * cell_width)
        cv2.line(output, (x, 0), (x, height), (255, 255, 255), 2)
    for row in range(1, two_video_regional_feature_comparison__GRID_ROWS):
        y = int(row * cell_height)
        cv2.line(output, (0, y), (width, y), (255, 255, 255), 2)
    return output

def two_video_regional_feature_comparison__create_region_counts():
    return {(row, col): 0 for row in range(two_video_regional_feature_comparison__GRID_ROWS) for col in range(two_video_regional_feature_comparison__GRID_COLS)}

def two_video_regional_feature_comparison__print_region_results(title, counts, total):
    print('\n', title)
    print('Region              Inliers       Percentage')
    for row in range(two_video_regional_feature_comparison__GRID_ROWS):
        for col in range(two_video_regional_feature_comparison__GRID_COLS):
            name = two_video_regional_feature_comparison__REGION_NAMES[row][col]
            count = counts[row, col]
            percentage = count / total * 100 if total > 0 else 0
            print(f'{name:20s} {count:7d} {percentage:13.2f}%')

def two_video_regional_feature_comparison__main():
    print('TRUSTVAULT TWO-VIDEO REGIONAL FEATURE COMPARISON')
    video1_path = input('Enter first video path: ').strip().strip('"')
    video2_path = input('Enter second video path: ').strip().strip('"')
    if not os.path.isfile(video1_path):
        print('ERROR: First video not found.')
        return
    if not os.path.isfile(video2_path):
        print('ERROR: Second video not found.')
        return
    try:
        start1 = float(input('Enter first video starting timestamp: '))
        start2 = float(input('Enter second video starting timestamp: '))
    except ValueError:
        print('ERROR: Enter valid timestamps.')
        return
    if start1 < 0 or start2 < 0:
        print('ERROR: Timestamps cannot be negative.')
        return
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    if not cap1.isOpened() or not cap2.isOpened():
        print('ERROR: Could not open both videos.')
        cap1.release()
        cap2.release()
        return
    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)
    total_frames1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps1 <= 0 or fps2 <= 0:
        print('ERROR: Invalid video FPS.')
        cap1.release()
        cap2.release()
        return
    sift = cv2.SIFT_create(nfeatures=2000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    total_good_matches = 0
    total_inliers = 0
    successful_comparisons = 0
    video1_region_totals = two_video_regional_feature_comparison__create_region_counts()
    video2_region_totals = two_video_regional_feature_comparison__create_region_counts()
    best_visualization = None
    best_inlier_count = -1
    print('\nAnalyzing', two_video_regional_feature_comparison__NUMBER_OF_COMPARISONS, 'frame pairs...')
    for pair_number in range(two_video_regional_feature_comparison__NUMBER_OF_COMPARISONS):
        timestamp1 = start1 + pair_number * two_video_regional_feature_comparison__TIME_INTERVAL
        timestamp2 = start2 + pair_number * two_video_regional_feature_comparison__TIME_INTERVAL
        frame1 = two_video_regional_feature_comparison__read_frame(cap1, timestamp1, fps1, total_frames1)
        frame2 = two_video_regional_feature_comparison__read_frame(cap2, timestamp2, fps2, total_frames2)
        if frame1 is None or frame2 is None:
            print('\nPair', pair_number + 1, 'could not be read. Stopping.')
            break
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
        print('\n---------- FRAME PAIR', pair_number + 1, '----------')
        print('Video 1 timestamp:', timestamp1, 'seconds')
        print('Video 2 timestamp:', timestamp2, 'seconds')
        if descriptors1 is None or descriptors2 is None:
            print('Not enough descriptors in these frames.')
            continue
        if len(descriptors1) < 2 or len(descriptors2) < 2:
            print('Not enough descriptors for matching.')
            continue
        matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
        good_matches = []
        for match_pair in matches:
            if len(match_pair) < 2:
                continue
            first, second = match_pair
            if first.distance < two_video_regional_feature_comparison__RATIO_THRESHOLD * second.distance:
                good_matches.append(first)
        print('Video 1 keypoints:', len(keypoints1))
        print('Video 2 keypoints:', len(keypoints2))
        print('Good matches:', len(good_matches))
        if len(good_matches) < 4:
            print('Not enough good matches for RANSAC.')
            continue
        source_points = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        target_points = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(source_points, target_points, cv2.RANSAC, two_video_regional_feature_comparison__RANSAC_THRESHOLD)
        if homography is None or mask is None:
            print('RANSAC could not estimate a transformation.')
            continue
        if not np.all(np.isfinite(homography)):
            print('Invalid transformation.')
            continue
        inlier_flags = mask.ravel().astype(bool)
        inlier_matches = [match for match, is_inlier in zip(good_matches, inlier_flags) if is_inlier]
        inlier_count = len(inlier_matches)
        outlier_count = len(good_matches) - inlier_count
        print('RANSAC inliers:', inlier_count)
        print('RANSAC outliers:', outlier_count)
        if inlier_count == 0:
            print('No geometrically consistent matches.')
            continue
        successful_comparisons += 1
        total_good_matches += len(good_matches)
        total_inliers += inlier_count
        height1, width1 = gray1.shape
        height2, width2 = gray2.shape
        pair_region1 = two_video_regional_feature_comparison__create_region_counts()
        pair_region2 = two_video_regional_feature_comparison__create_region_counts()
        for match in inlier_matches:
            x1, y1 = keypoints1[match.queryIdx].pt
            x2, y2 = keypoints2[match.trainIdx].pt
            region1 = two_video_regional_feature_comparison__get_region(x1, y1, width1, height1)
            region2 = two_video_regional_feature_comparison__get_region(x2, y2, width2, height2)
            pair_region1[region1] += 1
            pair_region2[region2] += 1
        for region in video1_region_totals:
            video1_region_totals[region] += pair_region1[region]
            video2_region_totals[region] += pair_region2[region]
        two_video_regional_feature_comparison__print_region_results('VIDEO 1 REGIONAL INLIERS', pair_region1, inlier_count)
        two_video_regional_feature_comparison__print_region_results('VIDEO 2 REGIONAL INLIERS', pair_region2, inlier_count)
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            display_frame1 = two_video_regional_feature_comparison__create_region_grid(frame1)
            display_frame2 = two_video_regional_feature_comparison__create_region_grid(frame2)
            best_visualization = cv2.drawMatches(display_frame1, keypoints1, display_frame2, keypoints2, inlier_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cap1.release()
    cap2.release()
    print('\n========== FINAL SUMMARY ==========')
    print('Successful comparisons:', successful_comparisons)
    print('Total good matches:', total_good_matches)
    print('Total RANSAC inliers:', total_inliers)
    if successful_comparisons == 0:
        print('No successful comparisons.')
        print('Try different timestamps or clearer frames.')
        return
    two_video_regional_feature_comparison__print_region_results('VIDEO 1 AGGREGATE REGIONAL INLIERS', video1_region_totals, total_inliers)
    two_video_regional_feature_comparison__print_region_results('VIDEO 2 AGGREGATE REGIONAL INLIERS', video2_region_totals, total_inliers)
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'two_video_regional_comparison.jpg')
    if best_visualization is not None:
        if cv2.imwrite(output_path, best_visualization):
            print('\nBest comparison visualization saved:')
            print(output_path)
        else:
            print('\nERROR: Could not save visualization.')
    print('\nNOTE:')
    print("Each video's regions are measured independently.")
    print('The same physical area may appear in different grid cells.')
    print('Repeated matches may be counted across multiple frame pairs.')
    print('RANSAC inliers indicate geometric consistency, not authenticity.')
    print('Timestamp pairs are experimental, not confirmed synchronization.')
    print('Results do not prove video manipulation.')
    print('====================================')

def main():
    options = {"1": ("3x3 residual and brightness analysis", regional_residual_analysis__main),
               "2": ("three-band regional matching", region_wise_analysis__main),
               "3": ("temporal three-band consistency", temporal_region_consistency__main),
               "4": ("two-video 3x3 feature comparison", two_video_regional_feature_comparison__main)}
    for key, (label, _) in options.items(): print(f"{key}) {label}")
    choice = input("Choose analysis: ").strip()
    if choice in options: return options[choice][1]()
    print("Unknown mode.")

if __name__ == "__main__": main()

run_regional_residual_analysis = regional_residual_analysis__main
compare_vertical_regions = region_wise_analysis__analyze_frames
compare_temporal_regions = temporal_region_consistency__compare_frames
compare_nine_region_features = two_video_regional_feature_comparison__main
