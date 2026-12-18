"""Consolidated TrustVault video analysis module.

Legacy algorithm symbols are prefixed by their source module name.
"""

# --- Consolidated from feature_matcher.py; symbols keep a source prefix. ---
import os
import cv2

def feature_matcher__match_video_features(video1_path, video2_path, timestamp_seconds=5):
    if not os.path.exists(video1_path):
        return {'status': 'ERROR', 'message': 'First video not found.'}
    if not os.path.exists(video2_path):
        return {'status': 'ERROR', 'message': 'Second video not found.'}
    video1 = cv2.VideoCapture(video1_path)
    video2 = cv2.VideoCapture(video2_path)
    if not video1.isOpened() or not video2.isOpened():
        video1.release()
        video2.release()
        return {'status': 'ERROR', 'message': 'Unable to open videos.'}
    try:
        fps1 = video1.get(cv2.CAP_PROP_FPS)
        fps2 = video2.get(cv2.CAP_PROP_FPS)
        if fps1 <= 0 or fps2 <= 0 or timestamp_seconds < 0:
            return {'status': 'ERROR', 'message': 'Invalid FPS or timestamp.'}
        video1.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        video2.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        success1, frame1 = video1.read()
        success2, frame2 = video2.read()
        if not success1 or not success2:
            return {'status': 'ERROR', 'message': 'Could not read selected frames.'}
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=1000)
        keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)
        if descriptors1 is None or descriptors2 is None:
            return {'status': 'SUCCESS', 'message': 'Not enough visual features detected.', 'video1_keypoints': len(keypoints1), 'video2_keypoints': len(keypoints2), 'good_matches': 0}
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
        good_matches = []
        for pair in matches:
            if len(pair) == 2:
                first, second = pair
                if first.distance < 0.75 * second.distance:
                    good_matches.append(first)
        return {'status': 'SUCCESS', 'timestamp_seconds': timestamp_seconds, 'video1_keypoints': len(keypoints1), 'video2_keypoints': len(keypoints2), 'total_matches': len(matches), 'good_matches': len(good_matches), 'message': 'Feature matching completed. Match count alone does not prove authenticity.'}
    finally:
        video1.release()
        video2.release()

# --- Consolidated from sift_matcher.py; symbols keep a source prefix. ---
import os
import cv2
import numpy as np

def sift_matcher__match_videos_with_sift(video1_path, video2_path, timestamp_seconds=5):
    if not os.path.exists(video1_path):
        return {'status': 'ERROR', 'message': 'First video not found.'}
    if not os.path.exists(video2_path):
        return {'status': 'ERROR', 'message': 'Second video not found.'}
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    try:
        if not cap1.isOpened() or not cap2.isOpened():
            return {'status': 'ERROR', 'message': 'Could not open videos.'}
        cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        success1, frame1 = cap1.read()
        success2, frame2 = cap2.read()
        if not success1 or not success2:
            return {'status': 'ERROR', 'message': 'Could not read frames.'}
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        if not hasattr(cv2, 'SIFT_create'):
            return {'status': 'ERROR', 'message': 'SIFT is not available in this OpenCV installation.'}
        sift = cv2.SIFT_create(nfeatures=1500)
        keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
        if descriptors1 is None or descriptors2 is None:
            return {'status': 'SUCCESS', 'message': 'Not enough features detected.', 'keypoints_video1': len(keypoints1), 'keypoints_video2': len(keypoints2), 'good_matches': 0}
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
        good_matches = []
        for pair in matches:
            if len(pair) == 2:
                first, second = pair
                if first.distance < 0.7 * second.distance:
                    good_matches.append(first)
        result = {'status': 'SUCCESS', 'timestamp_seconds': timestamp_seconds, 'keypoints_video1': len(keypoints1), 'keypoints_video2': len(keypoints2), 'good_matches': len(good_matches)}
        inlier_matches = []
        if len(good_matches) >= 4:
            points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 5.0)
            if homography is not None and mask is not None:
                inlier_matches = [match for match, is_inlier in zip(good_matches, mask.ravel()) if is_inlier]
                result['ransac_inliers'] = len(inlier_matches)
                result['ransac_outliers'] = len(good_matches) - len(inlier_matches)
            else:
                result['ransac_inliers'] = 0
                result['ransac_outliers'] = len(good_matches)
                result['message'] = 'RANSAC could not estimate transformation.'
        else:
            result['ransac_inliers'] = 0
            result['ransac_outliers'] = 0
            result['message'] = 'Not enough matches for RANSAC.'
        if inlier_matches:
            matches_to_draw = inlier_matches
        else:
            matches_to_draw = good_matches
        output = cv2.drawMatches(frame1, keypoints1, frame2, keypoints2, matches_to_draw, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sift_matches.jpg')
        if cv2.imwrite(output_path, output):
            result['visualization'] = output_path
        else:
            result['visualization'] = 'Could not save image.'
        result['message'] = result.get('message', 'SIFT matching completed. Results are visual indicators, not proof of authenticity.')
        return result
    finally:
        cap1.release()
        cap2.release()

# --- Consolidated from sift_multi_timestamp.py; symbols keep a source prefix. ---
import os
import cv2
import numpy as np

def sift_multi_timestamp__compare_at_timestamp(cap1, cap2, sift, timestamp):
    cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success1, frame1 = cap1.read()
    success2, frame2 = cap2.read()
    if not success1 or not success2:
        return None
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None:
        return {'timestamp': timestamp, 'keypoints1': len(kp1), 'keypoints2': len(kp2), 'good_matches': 0, 'inliers': 0, 'outliers': 0, 'message': 'Not enough features'}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in matches:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.7 * second.distance:
                good_matches.append(first)
    inliers = 0
    outliers = 0
    message = 'Comparison completed'
    if len(good_matches) >= 4:
        points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 5.0)
        if homography is not None and mask is not None:
            inliers = int(mask.ravel().sum())
            outliers = len(good_matches) - inliers
        else:
            outliers = len(good_matches)
            message = 'RANSAC could not estimate transformation'
    else:
        message = 'Not enough matches for RANSAC'
    return {'timestamp': timestamp, 'keypoints1': len(kp1), 'keypoints2': len(kp2), 'good_matches': len(good_matches), 'inliers': inliers, 'outliers': outliers, 'message': message}

def sift_multi_timestamp__compare_videos(video1_path, video2_path, interval=5):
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
        fps1 = cap1.get(cv2.CAP_PROP_FPS)
        fps2 = cap2.get(cv2.CAP_PROP_FPS)
        frames1 = cap1.get(cv2.CAP_PROP_FRAME_COUNT)
        frames2 = cap2.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps1 <= 0 or fps2 <= 0:
            print('ERROR: Invalid video FPS.')
            return
        duration1 = frames1 / fps1
        duration2 = frames2 / fps2
        common_duration = min(duration1, duration2)
        sift = cv2.SIFT_create(nfeatures=1500)
        print('\n========== MULTI-TIMESTAMP SIFT ==========')
        print('Video 1 duration:', round(duration1, 2), 'seconds')
        print('Video 2 duration:', round(duration2, 2), 'seconds')
        print('Common duration:', round(common_duration, 2), 'seconds')
        timestamp = 0
        successful_comparisons = 0
        while timestamp < common_duration:
            result = sift_multi_timestamp__compare_at_timestamp(cap1, cap2, sift, timestamp)
            if result is not None:
                successful_comparisons += 1
                print('\nTimestamp:', result['timestamp'], 'seconds')
                print('Keypoints Video 1:', result['keypoints1'])
                print('Keypoints Video 2:', result['keypoints2'])
                print('Good matches:', result['good_matches'])
                print('RANSAC inliers:', result['inliers'])
                print('RANSAC outliers:', result['outliers'])
                print('Message:', result['message'])
            timestamp += interval
        print('\n==========================================')
        print('Successful frame comparisons:', successful_comparisons)
        print('NOTE: Matching results are visual indicators,')
        print('not proof of video authenticity.')
    finally:
        cap1.release()
        cap2.release()

# --- Consolidated from ransac_matcher.py; symbols keep a source prefix. ---
import os
import cv2

def ransac_matcher__match_video_with_ransac(video1_path, video2_path, timestamp_seconds=5):
    if not os.path.exists(video1_path):
        return {'status': 'ERROR', 'message': 'First video not found.'}
    if not os.path.exists(video2_path):
        return {'status': 'ERROR', 'message': 'Second video not found.'}
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)
    try:
        if not cap1.isOpened() or not cap2.isOpened():
            return {'status': 'ERROR', 'message': 'Could not open videos.'}
        cap1.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        cap2.set(cv2.CAP_PROP_POS_MSEC, timestamp_seconds * 1000)
        success1, frame1 = cap1.read()
        success2, frame2 = cap2.read()
        if not success1 or not success2:
            return {'status': 'ERROR', 'message': 'Could not read frames at selected timestamp.'}
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=1000)
        keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
        keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)
        if descriptors1 is None or descriptors2 is None:
            return {'status': 'SUCCESS', 'message': 'Not enough visual features.', 'keypoints_video1': len(keypoints1), 'keypoints_video2': len(keypoints2), 'good_matches': 0, 'ransac_inliers': 0, 'ransac_outliers': 0}
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
        good_matches = []
        for pair in matches:
            if len(pair) == 2:
                first, second = pair
                if first.distance < 0.75 * second.distance:
                    good_matches.append(first)
        if len(good_matches) < 4:
            return {'status': 'SUCCESS', 'message': 'Not enough good matches for RANSAC.', 'keypoints_video1': len(keypoints1), 'keypoints_video2': len(keypoints2), 'good_matches': len(good_matches), 'ransac_inliers': 0, 'ransac_outliers': 0}
        points1 = [keypoints1[m.queryIdx].pt for m in good_matches]
        points2 = [keypoints2[m.trainIdx].pt for m in good_matches]
        import numpy as np
        points1 = np.float32(points1).reshape(-1, 1, 2)
        points2 = np.float32(points2).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 5.0)
        if homography is None or mask is None:
            return {'status': 'SUCCESS', 'message': 'RANSAC could not estimate a reliable transformation.', 'keypoints_video1': len(keypoints1), 'keypoints_video2': len(keypoints2), 'good_matches': len(good_matches), 'ransac_inliers': 0, 'ransac_outliers': len(good_matches)}
        inliers = int(mask.ravel().sum())
        outliers = len(good_matches) - inliers
        return {'status': 'SUCCESS', 'timestamp_seconds': timestamp_seconds, 'keypoints_video1': len(keypoints1), 'keypoints_video2': len(keypoints2), 'good_matches': len(good_matches), 'ransac_inliers': inliers, 'ransac_outliers': outliers, 'message': 'RANSAC comparison completed. Results are visual indicators, not proof of authenticity.'}
    finally:
        cap1.release()
        cap2.release()

# --- Consolidated from spatial_match_verification.py; symbols keep a source prefix. ---
import os
import cv2
import numpy as np

def spatial_match_verification__extract_frame(video_path, timestamp):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError('Could not open: ' + video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success, frame = cap.read()
    cap.release()
    if not success:
        raise ValueError('Could not read frame at ' + str(timestamp) + ' seconds')
    return frame

def spatial_match_verification__calculate_spatial_coverage(points, width, height, grid_size=4):
    if len(points) == 0:
        return {'occupied_cells': 0, 'grid_coverage_percent': 0, 'bounding_area_percent': 0}
    occupied_cells = set()
    for point in points:
        x, y = point
        col = min(int(x / width * grid_size), grid_size - 1)
        row = min(int(y / height * grid_size), grid_size - 1)
        occupied_cells.add((row, col))
    grid_coverage = len(occupied_cells) / (grid_size * grid_size) * 100
    points_array = np.float32(points)
    x_min = np.min(points_array[:, 0])
    x_max = np.max(points_array[:, 0])
    y_min = np.min(points_array[:, 1])
    y_max = np.max(points_array[:, 1])
    bounding_area = max(0, x_max - x_min) * max(0, y_max - y_min)
    frame_area = width * height
    bounding_coverage = bounding_area / frame_area * 100
    return {'occupied_cells': len(occupied_cells), 'grid_coverage_percent': round(grid_coverage, 2), 'bounding_area_percent': round(bounding_coverage, 2)}

def spatial_match_verification__verify_spatial_matches(video1, video2, time1, time2):
    frame1 = spatial_match_verification__extract_frame(video1, time1)
    frame2 = spatial_match_verification__extract_frame(video2, time2)
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1500)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    print('\n========== SPATIAL MATCH VERIFICATION ==========')
    if des1 is None or des2 is None:
        print('Not enough visual features.')
        return
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in matches:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.7 * second.distance:
                good_matches.append(first)
    print('Good matches:', len(good_matches))
    if len(good_matches) < 4:
        print('Not enough matches for RANSAC.')
        return
    points1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    points2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 5.0)
    if homography is None or mask is None:
        print('RANSAC could not estimate transformation.')
        return
    inlier_indices = np.where(mask.ravel() == 1)[0]
    inlier_matches = [good_matches[i] for i in inlier_indices]
    inlier_points1 = [kp1[m.queryIdx].pt for m in inlier_matches]
    inlier_points2 = [kp2[m.trainIdx].pt for m in inlier_matches]
    print('RANSAC inliers:', len(inlier_matches))
    print('RANSAC outliers:', len(good_matches) - len(inlier_matches))
    height1, width1 = gray1.shape
    height2, width2 = gray2.shape
    coverage1 = spatial_match_verification__calculate_spatial_coverage(inlier_points1, width1, height1)
    coverage2 = spatial_match_verification__calculate_spatial_coverage(inlier_points2, width2, height2)
    print('\nVIDEO 1 SPATIAL COVERAGE')
    for key, value in coverage1.items():
        print(key + ':', value)
    print('\nVIDEO 2 SPATIAL COVERAGE')
    for key, value in coverage2.items():
        print(key + ':', value)
    output = cv2.drawMatches(frame1, kp1, frame2, kp2, inlier_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spatial_matches.jpg')
    if cv2.imwrite(output_path, output):
        print('\nVisualization saved:', output_path)
    print('\nNOTE:')
    print('Spatial coverage describes feature distribution.')
    print('It does not prove video authenticity or event identity.')
    print('================================================')

# --- Consolidated from background_feature_analysis.py; symbols keep a source prefix. ---
import cv2
import os
background_feature_analysis__RATIO_THRESHOLD = 0.7
background_feature_analysis__RANSAC_THRESHOLD = 5.0

def background_feature_analysis__extract_frame(video_path, timestamp):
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

def background_feature_analysis__analyze_frames(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=2000)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < background_feature_analysis__RATIO_THRESHOLD * n.distance:
                good_matches.append(m)
    inliers = 0
    mask = None
    if len(good_matches) >= 4:
        import numpy as np
        points1 = []
        points2 = []
        for match in good_matches:
            points1.append(kp1[match.queryIdx].pt)
            points2.append(kp2[match.trainIdx].pt)
        points1 = np.float32(points1).reshape(-1, 1, 2)
        points2 = np.float32(points2).reshape(-1, 1, 2)
        matrix, mask = cv2.findHomography(points1, points2, cv2.RANSAC, background_feature_analysis__RANSAC_THRESHOLD)
        if mask is not None:
            inliers = int(mask.sum())
    return (kp1, kp2, good_matches, inliers, mask)

def background_feature_analysis__main():
    print('TRUSTVAULT BACKGROUND FEATURE ANALYSIS')
    video1 = input('Enter first video path: ').strip().strip('"')
    video2 = input('Enter second video path: ').strip().strip('"')
    time1 = float(input('Enter first video timestamp: '))
    time2 = float(input('Enter second video timestamp: '))
    frame1 = background_feature_analysis__extract_frame(video1, time1)
    frame2 = background_feature_analysis__extract_frame(video2, time2)
    if frame1 is None or frame2 is None:
        return
    result = background_feature_analysis__analyze_frames(frame1, frame2)
    if result is None:
        print('Not enough visual features to compare.')
        return
    kp1, kp2, good_matches, inliers, mask = result
    print('\n========== BACKGROUND FEATURE RESULTS ==========')
    print('Video 1 keypoints:', len(kp1))
    print('Video 2 keypoints:', len(kp2))
    print('Good matches:', len(good_matches))
    print('RANSAC inliers:', inliers)
    print('RANSAC outliers:', len(good_matches) - inliers)
    if mask is not None:
        output = cv2.drawMatches(frame1, kp1, frame2, kp2, good_matches, None, matchesMask=mask.ravel().tolist(), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    else:
        output = cv2.drawMatches(frame1, kp1, frame2, kp2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    output_path = os.path.join('video_analysis', 'background_feature_matches.jpg')
    cv2.imwrite(output_path, output)
    print('\nVisualization saved:', os.path.abspath(output_path))
    print('\nNOTE:')
    print('This compares general visual features.')
    print('It does not isolate background objects.')
    print('It does not establish event identity or authenticity.')
    print('================================================')

# --- Consolidated from sequence_consistency.py; symbols keep a source prefix. ---
import cv2
import os
sequence_consistency__RATIO_THRESHOLD = 0.7
sequence_consistency__RANSAC_THRESHOLD = 5.0

def sequence_consistency__extract_frame(video_path, timestamp):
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

def sequence_consistency__compare_frames(frame1, frame2):
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=1500)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None:
        return (len(kp1), len(kp2), 0, 0)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in pairs:
        if len(pair) == 2:
            m, n = pair
            if m.distance < sequence_consistency__RATIO_THRESHOLD * n.distance:
                good_matches.append(m)
    inliers = 0
    if len(good_matches) >= 4:
        points1 = []
        points2 = []
        for match in good_matches:
            points1.append(kp1[match.queryIdx].pt)
            points2.append(kp2[match.trainIdx].pt)
        import numpy as np
        points1 = np.float32(points1).reshape(-1, 1, 2)
        points2 = np.float32(points2).reshape(-1, 1, 2)
        matrix, mask = cv2.findHomography(points1, points2, cv2.RANSAC, sequence_consistency__RANSAC_THRESHOLD)
        if mask is not None:
            inliers = int(mask.sum())
    return (len(kp1), len(kp2), len(good_matches), inliers)

def sequence_consistency__main():
    print('TRUSTVAULT SEQUENCE CONSISTENCY VERIFICATION')
    video1 = input('Enter first video path: ').strip().strip('"')
    video2 = input('Enter second video path: ').strip().strip('"')
    start1 = float(input('Enter first video starting timestamp: '))
    start2 = float(input('Enter second video starting timestamp: '))
    interval = 2
    number_of_samples = 5
    print('\n========== SEQUENCE RESULTS ==========')
    results = []
    for i in range(number_of_samples):
        time1 = start1 + i * interval
        time2 = start2 + i * interval
        frame1 = sequence_consistency__extract_frame(video1, time1)
        frame2 = sequence_consistency__extract_frame(video2, time2)
        if frame1 is None or frame2 is None:
            print('\nSkipping unavailable frame pair.')
            continue
        kp1, kp2, good, inliers = sequence_consistency__compare_frames(frame1, frame2)
        results.append(inliers)
        print('\nComparison', i + 1)
        print('Video 1 timestamp:', time1)
        print('Video 2 timestamp:', time2)
        print('Video 1 keypoints:', kp1)
        print('Video 2 keypoints:', kp2)
        print('Good matches:', good)
        print('RANSAC inliers:', inliers)
    print('\n========== SUMMARY ==========')
    print('Completed comparisons:', len(results))
    if results:
        print('Total RANSAC inliers:', sum(results))
        print('Average RANSAC inliers:', round(sum(results) / len(results), 2))
        print('Comparisons with at least one inlier:', sum((1 for value in results if value > 0)))
    print('\nNOTE:')
    print('Repeated geometric matches across frames can support')
    print('a candidate visual alignment.')
    print('They do not prove authenticity or event identity.')
    print('======================================')

def main():
    options = {
        "1": "ORB feature matching", "2": "SIFT matching", "3": "SIFT at multiple timestamps",
        "4": "RANSAC match diagnostic", "5": "spatial match verification",
        "6": "general feature diagnostic (legacy background tool)", "7": "sequence consistency",
    }
    for key, label in options.items(): print(f"{key}) {label}")
    choice = input("Choose analysis: ").strip()
    if choice == "6": return background_feature_analysis__main()
    if choice == "7": return sequence_consistency__main()
    first = input("First video path: ").strip().strip('\"')
    second = input("Second video path: ").strip().strip('\"')
    if choice == "3":
        interval = float(input("Timestamp interval seconds [5]: ") or "5")
        return sift_multi_timestamp__compare_videos(first, second, interval)
    if choice in ("1", "2", "4"):
        timestamp = float(input("Timestamp seconds: "))
        function = {"1": feature_matcher__match_video_features, "2": sift_matcher__match_videos_with_sift,
                    "4": ransac_matcher__match_video_with_ransac}[choice]
        return function(first, second, timestamp)
    if choice == "5":
        time1 = float(input("First video timestamp: ")); time2 = float(input("Second video timestamp: "))
        return spatial_match_verification__verify_spatial_matches(first, second, time1, time2)
    print("Unknown mode.")

if __name__ == "__main__": main()

match_orb_features = feature_matcher__match_video_features
match_sift_features = sift_matcher__match_videos_with_sift
compare_sift_timestamps = sift_multi_timestamp__compare_videos
match_with_ransac = ransac_matcher__match_video_with_ransac
verify_spatial_distribution = spatial_match_verification__verify_spatial_matches
analyze_general_features = background_feature_analysis__analyze_frames
compare_feature_sequence = sequence_consistency__compare_frames
