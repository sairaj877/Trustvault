"""Two independent workflows: process_image (single frame) and process_video (frame by frame + tracking)."""
import subprocess, itertools, os, cv2, numpy as np
from . import detector, redaction
VIDEO_EVERY = 5   # run the detector every 5th frame, track in between
HOLD = 15         # keep a region redacted this many frames after it was last seen
def probe(path, kind):
    if kind == 'image':
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if img is None: raise ValueError('Corrupted or unsupported image.')
        return {'width': img.shape[1], 'height': img.shape[0]}
    cap = cv2.VideoCapture(str(path)); ok, _ = cap.read()
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS); w, h = int(cap.get(3)), int(cap.get(4)); cap.release()
    if not ok or n <= 0 or fps <= 0: raise ValueError('Corrupted, empty or unsupported video.')
    return {'width': w, 'height': h, 'fps': round(fps, 3), 'frames': n, 'duration_seconds': round(n / fps, 2)}

def _redact_detection(img, kind, box, method, intensity, margin):
    if kind == 'plate':
        H, W = img.shape[:2]
        x, y, w, h = box
        x0, y0 = max(0, x - 3), max(0, y - 3)
        x1, y1 = min(W, x + w + 3), min(H, y + h + 3)
        redaction.apply(img, [x0, y0, x1 - x0, y1 - y0], method, intensity, 0.0)
    else:
        redaction.apply(img, box, method, intensity, margin)

def process_image(src, dst, s, prog=None):
    img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
    dets = detector.detect(img, s) if (s['faces'] or s['plates']) else []
    removed = set(s.get('remove', [])); keep = [d for i, d in enumerate(dets) if i not in removed]
    warn = ['Low-confidence %s detection (%.2f) at %s: check manually.' % (d['kind'], d['conf'], d['box']) for d in keep if d['conf'] < s['confidence'] + 0.15]
    for d in keep:
        margin = 0.25 if d['kind'] == 'face' else 0.0
        _redact_detection(img, d['kind'], d['box'], s['method'], s['intensity'], margin)
    for m in s.get('manual', []): redaction.apply(img, m, s['method'], s['intensity'], 0.0)
    if not keep and not s.get('manual'): warn.append('No faces or number plates were detected. This does not prove the image contains none.')
    ext = os.path.splitext(str(dst))[1].lower(); par = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in ('.jpg', '.jpeg') else [cv2.IMWRITE_WEBP_QUALITY, 95] if ext == '.webp' else []
    ok, buf = cv2.imencode(ext, img, par)
    if not ok: raise RuntimeError('Could not encode the redacted image.')
    with open(dst, 'xb') as f: f.write(buf.tobytes())
    if prog: prog(1, 1, 0, 0)
    return {'faces': sum(d['kind'] == 'face' for d in keep), 'plates': sum(d['kind'] == 'plate' for d in keep), 'detections_total': len(keep),
            'manual': len(s.get('manual', [])), 'warnings': warn, 'frames': 1}
def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0); return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)

def _features_in_box(gray, box):
    x, y, w, h = [int(v) for v in box]
    H, W = gray.shape[:2]; x0, y0 = max(0, x), max(0, y); x1, y1 = min(W, x + w), min(H, y + h)
    if x1 - x0 < 3 or y1 - y0 < 3: return None
    points = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], maxCorners=40, qualityLevel=0.01, minDistance=3)
    if points is not None: points += np.float32([[[x0, y0]]])
    return points

def _advance_tracks(prev_gray, gray, tracks):
    if prev_gray is None: return
    H, W = gray.shape[:2]
    for t in tracks:
        points = t.get('points')
        if points is None or len(points) < 3: continue
        moved, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None, winSize=(15, 15), maxLevel=2)
        if moved is None or status is None: t['points'] = None; continue
        good = status.reshape(-1) == 1
        if np.count_nonzero(good) < 3: t['points'] = None; continue
        delta = np.median(moved[good, 0, :] - points[good, 0, :], axis=0)
        x, y, w, h = t['box']; x = max(0, min(W - w, int(round(x + delta[0])))); y = max(0, min(H - h, int(round(y + delta[1]))))
        t['box'] = [x, y, w, h]; t['points'] = moved[good]

def process_video(src, dst, s, prog=None):
    cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS); w, h = int(cap.get(3)), int(cap.get(4)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cmd = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (w, h), '-r', str(fps), '-i', '-', '-i', str(src),
           '-map', '0:v:0', '-map', '1:a:0?', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '18',
           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', str(dst)]
    try: proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError: cap.release(); raise RuntimeError('FFmpeg is not installed or not on PATH.')
    tracks, closed, idx, prev_gray = [], [], 0, None
    try:
        for idx in itertools.count():
            ok, f = cap.read()
            if not ok: break
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            _advance_tracks(prev_gray, gray, tracks)
            if idx % VIDEO_EVERY == 0 and (s['faces'] or s['plates']):
                dets, used = detector.detect(f, s, fast=True), set()
                for t in tracks:
                    best = max(((_iou(t['box'], d['box']), j) for j, d in enumerate(dets) if j not in used and d['kind'] == t['kind']), default=(0, -1))
                    if best[0] > 0.15:
                        d = dets[best[1]]; used.add(best[1]); t['box'] = d['box'][:]; t['points'] = _features_in_box(gray, t['box']); t['seen'] = idx; t['hits'] += 1
                for j, d in enumerate(dets):
                    if j not in used: tracks.append({'kind': d['kind'], 'box': d['box'][:], 'points': _features_in_box(gray, d['box']), 'first': idx, 'seen': idx, 'hits': 1})
                closed += [t for t in tracks if idx - t['seen'] > HOLD]; tracks = [t for t in tracks if idx - t['seen'] <= HOLD]
            for t in tracks:
                margin = 0.65 if t['kind'] == 'face' else 0.0
                _redact_detection(f, t['kind'], t['box'], s['method'], s['intensity'], margin)
            for m in s.get('manual', []):
                if m.get('start', 0) <= idx <= m.get('end', 10 ** 9): redaction.apply(f, m['box'], s['method'], s['intensity'], 0.0)
            proc.stdin.write(f.tobytes())
            if prog and idx % 10 == 0: prog(idx + 1, n, sum(t['kind'] == 'face' for t in closed + tracks), sum(t['kind'] == 'plate' for t in closed + tracks))
            prev_gray = gray
        proc.stdin.close(); err = proc.stderr.read().decode(errors='ignore'); rc = proc.wait()
        if rc != 0: raise RuntimeError('FFmpeg encoding failed: ' + err[-300:])
    except Exception:
        proc.kill(); raise
    finally: cap.release()
    every = closed + tracks; warn = []
    for t in every:
        if t['hits'] == 1: warn.append('%s seen in only one detection (frame %d): possible false alarm or missed footage, review manually.' % (t['kind'].capitalize(), t['first']))
    if not every and not s.get('manual'): warn.append('No faces or number plates were detected. This does not prove the video contains none.')
    warn.append('Optical-flow tracking follows regions between detections but can lose fast-moving or occluded subjects. Review the video before release.')
    if prog: prog(idx, idx, sum(t['kind'] == 'face' for t in every), sum(t['kind'] == 'plate' for t in every))
    return {'faces': sum(t['kind'] == 'face' for t in every), 'plates': sum(t['kind'] == 'plate' for t in every), 'detections_total': sum(t['hits'] for t in every),
            'manual': len(s.get('manual', [])), 'warnings': warn[:50], 'frames': idx}
def validate_output(path, kind, frames):
    if not os.path.exists(path) or os.path.getsize(path) == 0: raise RuntimeError('Output file was not created.')
    if kind == 'image': return probe(path, 'image')
    m = probe(path, 'video')
    if abs(m['frames'] - frames) > 2: raise RuntimeError('Output frame count (%d) differs from input (%d).' % (m['frames'], frames))
    return m
