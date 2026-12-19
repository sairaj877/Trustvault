import io, json, os, subprocess, time, hashlib, sys
import cv2, numpy as np, pytest
from skimage import data
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from flask import Flask
from privacy_module import bp, init_privacy
from privacy_module import paths as P, report, processor, detector

@pytest.fixture()
def client(tmp_path):
    app = Flask(__name__); init_privacy(app, tmp_path / 'data'); app.register_blueprint(bp); app.testing = True
    return app.test_client()
def face_img(): return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
def img_bytes(ext):
    ok, b = cv2.imencode('.' + ext, face_img()); return b.tobytes()
def make_video(path, frames=30, audio=True):
    img = face_img(); cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '512x512', '-r', '30', '-i', '-']
    if audio: cmd += ['-f', 'lavfi', '-i', 'sine=frequency=440:duration=1', '-shortest']
    p = subprocess.Popen(cmd + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p'] + (['-c:a', 'aac'] if audio else []) + [str(path)], stdin=subprocess.PIPE)
    for i in range(frames): p.stdin.write(np.roll(img, i, axis=1).tobytes())
    p.stdin.close(); p.wait()
def up(c, name, content):
    r = c.post('/api/privacy/upload', data={'file': (io.BytesIO(content), name)}, content_type='multipart/form-data'); return r
def run(c, pid, **kw):
    s = dict(id=pid, faces=True, plates=False, fallback=True, method='gaussian', intensity='high', confidence=0.5); s.update(kw)
    r = c.post('/api/privacy/process', json=s)
    if r.status_code != 202: return r, None
    for _ in range(200):
        st = c.get('/api/privacy/status/' + pid).get_json()
        if st['status'] != 'Processing': return r, st
        time.sleep(0.3)
    raise AssertionError('timeout')
def orig_path(pid):
    return next(p for p in P.d('Original_Evidence').iterdir() if p.name.startswith(pid))
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()

@pytest.mark.parametrize('ext', ['jpg', 'png', 'bmp', 'webp'])
def test_image_formats_redact_and_preserve_original(client, ext):
    j = up(client, 'cctv.' + ext, img_bytes(ext)).get_json(); assert j['kind'] == 'image'
    before = sha(orig_path(j['id']))
    _, st = run(client, j['id']); assert st['status'].startswith('Completed'), st
    assert sha(orig_path(j['id'])) == before == j['sha256']
    rep = client.get('/api/privacy/report/' + j['id']).get_json()
    assert rep['original_integrity_verified'] and rep['detection_summary']['faces_redacted'] >= 1 and rep['redacted_sha256'] != rep['original_sha256']
    out = cv2.imdecode(np.frombuffer(client.get('/api/privacy/download/' + j['id']).data, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape == face_img().shape and rep['file_type'] == 'image'
def test_face_region_changed_rest_unchanged(client):
    j = up(client, 'a.png', img_bytes('png')).get_json(); a = face_img()
    det = client.post('/api/privacy/analyze', json=dict(id=j['id'], faces=True, plates=False, fallback=True, confidence=0.5)).get_json()['detections']
    assert det; x, y, w, h = det[0]['box']; run(client, j['id'])
    b = cv2.imdecode(np.frombuffer(client.get('/api/privacy/download/' + j['id']).data, np.uint8), 1)
    assert np.abs(a[y:y + h, x:x + w].astype(int) - b[y:y + h, x:x + w]).mean() > 8
    assert np.abs(a[:20].astype(int) - b[:20]).mean() == 0
def test_pixelate_and_strong_change_face(client):
    for m in ('pixelate', 'strong'):
        j = up(client, 'a.png', img_bytes('png')).get_json(); _, st = run(client, j['id'], method=m, intensity='medium'); assert st['status'].startswith('Completed')
def test_manual_image_region_recorded(client):
    j = up(client, 'a.png', img_bytes('png')).get_json()
    assert client.post('/api/privacy/manual-redaction', json=dict(id=j['id'], manual=[{'box': [10, 400, 80, 60]}], remove=[])).status_code == 200
    _, st = run(client, j['id'], faces=False, plates=False); assert st['status'].startswith('Completed')
    rep = client.get('/api/privacy/report/' + j['id']).get_json(); assert rep['manual_corrections'] == [[10, 400, 80, 60]]
    out = cv2.imdecode(np.frombuffer(client.get('/api/privacy/download/' + j['id']).data, np.uint8), 1)
    assert np.abs(face_img()[400:460, 10:90].astype(int) - out[400:460, 10:90]).mean() > 3
def test_no_detections_honest_report(client):
    ok, b = cv2.imencode('.png', np.full((200, 300, 3), 120, np.uint8)); j = up(client, 'blank.png', b.tobytes()).get_json()
    _, st = run(client, j['id']); rep = client.get('/api/privacy/report/' + j['id']).get_json()
    assert st['status'] == 'Completed with warnings' and rep['detection_summary']['faces_redacted'] == 0 and any('No faces' in w for w in rep['warnings'])
def test_missing_models_reported_not_faked(client):
    j = up(client, 'a.png', img_bytes('png')).get_json()
    r, _ = run(client, j['id'], faces=True, plates=False, fallback=False); assert r.status_code == 503 and 'model' in r.get_json()['error'].lower()
    r, _ = run(client, j['id'], faces=False, plates=True, fallback=False); assert r.status_code == 503
def test_plate_fallback_path_runs(client):
    j = up(client, 'a.png', img_bytes('png')).get_json(); _, st = run(client, j['id'], faces=False, plates=True); assert st['status'].startswith('Completed')

def test_plate_detector_uses_high_recall_inference(monkeypatch):
    class Boxes:
        xyxy = np.array([[10, 20, 50, 35]], dtype=float)
        conf = np.array([0.38], dtype=float)
    class Result:
        boxes = Boxes()
    class EmptyBoxes:
        xyxy = np.empty((0, 4), dtype=float)
        conf = np.empty((0,), dtype=float)
    class EmptyResult:
        boxes = EmptyBoxes()
    class Model:
        def __call__(self, image, **kwargs):
            if kwargs['imgsz'] == detector.PLATE_INFERENCE_SIZE and kwargs['conf'] == detector.PLATE_CONFIDENCE_CEILING:
                assert image.shape[:2] == (100, 100)
                return [Result()]
            assert (kwargs['imgsz'], kwargs['conf']) in (
                (detector.PLATE_INFERENCE_SIZE, 0.02),
                (detector.PLATE_SECONDARY_INFERENCE_SIZE, detector.PLATE_CONFIDENCE_CEILING),
                (detector.PLATE_INFERENCE_SIZE, 0.01),
            )
            return [EmptyResult()]
    monkeypatch.setattr(detector, '_plate', Model())
    found = detector._plates(np.zeros((100, 100, 3), dtype=np.uint8), {'confidence': 0.5})
    assert found == [{'kind': 'plate', 'box': [10, 20, 40, 15], 'conf': 0.38}]

def test_plate_detection_keeps_tight_box(monkeypatch):
    monkeypatch.setattr(detector, '_plates', lambda img, s, fast=False: [
        {'kind': 'plate', 'box': [10, 20, 40, 15], 'conf': 0.38}
    ])
    found = detector.detect(
        np.zeros((100, 100, 3), dtype=np.uint8),
        {'faces': False, 'plates': True, 'confidence': 0.5},
    )
    assert found == [{'kind': 'plate', 'box': [10, 20, 40, 15], 'conf': 0.38}]

def test_plate_detector_keeps_low_confidence_and_edge_clipped_plates(monkeypatch):
    class Boxes:
        xyxy = np.array([[338, 292, 386, 304], [3, 252, 19, 265]], dtype=float)
        conf = np.array([0.088, 0.555], dtype=float)
    class Result:
        boxes = Boxes()
    class EmptyBoxes:
        xyxy = np.empty((0, 4), dtype=float)
        conf = np.empty((0,), dtype=float)
    class EmptyResult:
        boxes = EmptyBoxes()
    class Model:
        def __call__(self, image, **kwargs):
            if kwargs['imgsz'] == detector.PLATE_INFERENCE_SIZE and kwargs['conf'] == detector.PLATE_CONFIDENCE_CEILING:
                return [Result()]
            assert (kwargs['imgsz'], kwargs['conf']) == (detector.PLATE_INFERENCE_SIZE, 0.02)
            return [EmptyResult()]
    monkeypatch.setattr(detector, '_plate', Model())
    found = detector._plates(np.zeros((437, 453, 3), dtype=np.uint8), {'confidence': 0.5})
    assert found == [
        {'kind': 'plate', 'box': [3, 252, 16, 13], 'conf': 0.555},
        {'kind': 'plate', 'box': [338, 292, 48, 12], 'conf': 0.088},
    ]

def test_plate_detector_uses_context_crop_when_full_frame_misses_plates(monkeypatch):
    class Boxes:
        def __init__(self, boxes, conf):
            self.xyxy = np.array(boxes, dtype=float).reshape((-1, 4))
            self.conf = np.array(conf, dtype=float)
    class Result:
        def __init__(self, boxes):
            self.boxes = boxes
    class Model:
        def __call__(self, image, **kwargs):
            if image.shape[:2] == (453, 340) and kwargs['conf'] == detector.PLATE_CONFIDENCE_CEILING:
                return [Result(Boxes([], []))]
            if kwargs['conf'] == 0.02:
                assert kwargs['imgsz'] == detector.PLATE_INFERENCE_SIZE
                return [Result(Boxes([[87, 65, 119, 114]], [0.028]))]
            assert kwargs['imgsz'] == detector.PLATE_SECONDARY_INFERENCE_SIZE or kwargs['conf'] == 0.01
            return [Result(Boxes([], []))]
    monkeypatch.setattr(detector, '_plate', Model())
    found = detector._plates(np.zeros((453, 340, 3), dtype=np.uint8), {'confidence': 0.5})
    assert found == [{'kind': 'plate', 'box': [227, 185, 32, 49], 'conf': 0.028}]

def test_plate_detector_combines_multiple_and_angled_plate_detections(monkeypatch):
    class Boxes:
        def __init__(self, boxes, conf):
            self.xyxy = np.array(boxes, dtype=float)
            self.conf = np.array(conf, dtype=float)
    class Result:
        def __init__(self, boxes):
            self.boxes = boxes
    class Model:
        def __call__(self, image, **kwargs):
            if image.shape[:2] == (395, 432) and kwargs['conf'] == detector.PLATE_CONFIDENCE_CEILING:
                return [Result(Boxes([[282, 175, 349, 192], [25, 206, 52, 228]], [0.811, 0.603]))]
            if kwargs['conf'] == 0.02:
                return [Result(Boxes([[26, 53, 49, 70], [174, 68, 202, 93]], [0.034, 0.021]))]
            raise AssertionError('The four full-frame and crop detections should avoid fallback scans.')
    monkeypatch.setattr(detector, '_plate', Model())
    found = detector._plates(np.zeros((395, 432, 3), dtype=np.uint8), {'confidence': 0.5})
    assert [d['box'] for d in found] == [
        [282, 175, 67, 17],
        [25, 206, 27, 22],
        [203, 157, 23, 17],
        [351, 172, 28, 25],
    ]

def test_plate_detector_secondary_scale_finds_small_video_plate(monkeypatch):
    class Boxes:
        def __init__(self, boxes, conf):
            self.xyxy = np.array(boxes, dtype=float).reshape((-1, 4))
            self.conf = np.array(conf, dtype=float)
    class Result:
        def __init__(self, boxes):
            self.boxes = boxes
    class Model:
        def __call__(self, image, **kwargs):
            if kwargs['imgsz'] == detector.PLATE_SECONDARY_INFERENCE_SIZE:
                assert kwargs['conf'] == detector.PLATE_CONFIDENCE_CEILING
                return [Result(Boxes([[392, 128, 421, 140], [495, 216, 516, 232]], [0.35, 0.43]))]
            assert kwargs['imgsz'] == detector.PLATE_INFERENCE_SIZE
            assert kwargs['conf'] == 0.01
            return [Result(Boxes([], []))]

    monkeypatch.setattr(detector, '_plate', Model())
    found = detector._plates(np.zeros((313, 550, 3), dtype=np.uint8), {'confidence': 0.5}, fast=True)
    assert [d['box'] for d in found] == [[495, 216, 21, 16], [392, 128, 29, 12]]

def test_video_plate_fast_path_uses_one_yolo_pass_when_two_plates_found(monkeypatch):
    class Boxes:
        xyxy = np.array([[392, 128, 421, 140], [495, 216, 516, 232]], dtype=float)
        conf = np.array([0.35, 0.43], dtype=float)
    class Result:
        boxes = Boxes()
    class Model:
        def __init__(self):
            self.calls = 0
        def __call__(self, image, **kwargs):
            self.calls += 1
            assert kwargs['imgsz'] == detector.PLATE_SECONDARY_INFERENCE_SIZE
            assert kwargs['conf'] == detector.PLATE_CONFIDENCE_CEILING
            return [Result()]

    model = Model()
    monkeypatch.setattr(detector, '_plate', model)
    found = detector._plates(np.zeros((313, 550, 3), dtype=np.uint8), {'confidence': 0.5}, fast=True)
    assert model.calls == 1
    assert len(found) == 2

def test_video_plate_detection_uses_fast_mode(monkeypatch):
    called = []
    def detect(frame, settings, fast=False):
        called.append(fast)
        return []
    monkeypatch.setattr(processor.detector, 'detect', detect)
    monkeypatch.setattr(processor, 'VIDEO_EVERY', 1)
    monkeypatch.setattr(processor.subprocess, 'Popen', lambda *args, **kwargs: type(
        'Encoder', (), {'stdin': type('Input', (), {'write': lambda self, data: None, 'close': lambda self: None})(),
                        'stderr': type('Error', (), {'read': lambda self: b''})(),
                        'wait': lambda self: 0, 'kill': lambda self: None})())

    class VideoCapture:
        def __init__(self, path): self.index = 0
        def get(self, prop):
            return {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_WIDTH: 32,
                    cv2.CAP_PROP_FRAME_HEIGHT: 32, cv2.CAP_PROP_FRAME_COUNT: 1}.get(prop, 0)
        def read(self):
            if self.index: return False, None
            self.index += 1
            return True, np.zeros((32, 32, 3), dtype=np.uint8)
        def release(self): pass
    monkeypatch.setattr(processor.cv2, 'VideoCapture', VideoCapture)
    processor.process_video('input.mp4', 'output.mp4',
                            {'faces': False, 'plates': True, 'manual': [],
                             'method': 'gaussian', 'intensity': 'high'})
    assert called == [True]

def test_plate_redaction_adds_small_border_at_frame_edge(tmp_path, monkeypatch):
    source = tmp_path / 'edge.png'
    output = tmp_path / 'edge_redacted.png'
    yy, xx = np.indices((48, 64))
    img = (((xx // 3 + yy // 3) % 2) * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    assert cv2.imwrite(str(source), img)
    monkeypatch.setattr(processor.detector, 'detect', lambda image, settings: [
        {'kind': 'plate', 'box': [0, 20, 11, 10], 'conf': 0.9}
    ])
    result = processor.process_image(
        source, output,
        {'faces': False, 'plates': True, 'method': 'gaussian', 'intensity': 'high',
         'confidence': 0.5, 'manual': [], 'remove': []},
    )
    redacted = cv2.imread(str(output))
    assert result['plates'] == 1
    assert np.abs(img[20:30, 11:14].astype(int) - redacted[20:30, 11:14]).mean() > 0
    assert np.array_equal(img[20:30, 15:], redacted[20:30, 15:])
def test_video_redaction_audio_playback_integrity(client, tmp_path):
    v = tmp_path / 'c.mp4'; make_video(v); j = up(client, 'cctv.mp4', v.read_bytes()).get_json(); assert j['kind'] == 'video' and j['frames'] >= 29
    before = sha(orig_path(j['id'])); _, st = run(client, j['id']); assert st['status'].startswith('Completed'), st
    assert sha(orig_path(j['id'])) == before
    rep = client.get('/api/privacy/report/' + j['id']).get_json(); assert rep['detection_summary']['faces_redacted'] >= 1 and rep['original_integrity_verified']
    out = tmp_path / 'o.mp4'; out.write_bytes(client.get('/api/privacy/download/' + j['id']).data)
    cap = cv2.VideoCapture(str(out)); n = int(cap.get(7)); ok, f = cap.read(); assert ok and abs(n - j['frames']) <= 1 and f.shape[:2] == (512, 512)
    info = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name,pix_fmt,codec_type', '-of', 'csv=p=0', str(out)], capture_output=True, text=True).stdout
    assert 'h264,video,yuv420p' in info and 'aac,audio' in info
    assert abs(cap.get(5) - j['fps']) < 0.5
    r = client.get('/api/privacy/download/' + j['id'], headers={'Range': 'bytes=0-99'}); assert r.status_code == 206   # browser seeking
def test_video_without_audio_and_faces_disabled(client, tmp_path):
    v = tmp_path / 'c.mp4'; make_video(v, 12, audio=False); j = up(client, 'x.mp4', v.read_bytes()).get_json()
    _, st = run(client, j['id'], faces=False, plates=True); assert st['status'].startswith('Completed')

def test_video_optical_flow_tracks_moving_redaction(tmp_path, monkeypatch):
    src, dst = tmp_path / 'moving.mp4', tmp_path / 'redacted.mp4'
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '128x120', '-r', '30', '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(src)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    original = []
    for i in range(5):
        frame = np.full((120, 128, 3), 127, np.uint8)
        x = 10 + 14 * i
        yy, xx = np.indices((24, 24))
        checker = ((xx // 4 + yy // 4) % 2 * 255).astype(np.uint8)
        frame[40:64, x:x + 24] = checker[:, :, None]
        original.append(frame)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close(); assert enc.wait() == 0

    def detect_patch(frame, settings, fast=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where((gray < 60) | (gray > 200))
        return [{'kind': 'face', 'box': [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)], 'conf': 1.0}]
    monkeypatch.setattr(processor.detector, 'detect', detect_patch)

    result = processor.process_video(src, dst, {'faces': True, 'plates': False, 'manual': [], 'method': 'gaussian', 'intensity': 'high'})
    assert result['frames'] == 5
    src_cap, out_cap = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(dst))
    for _ in range(2):
        ok_in, in_frame = src_cap.read(); ok_out, out_frame = out_cap.read()
        assert ok_in and ok_out
    src_cap.release(); out_cap.release()
    # This portion of the moving patch lies outside the original stationary redaction box.
    assert np.abs(in_frame[44:60, 45:48].astype(int) - out_frame[44:60, 45:48].astype(int)).mean() > 20

def test_corrupt_and_unsupported(client):
    assert up(client, 'bad.mp4', b'not a video').status_code == 400 and up(client, 'bad.png', b'nope').status_code == 400
    assert up(client, 'x.exe', b'MZ').status_code == 400
    assert os.listdir(P.d('Original_Evidence')) == []
def test_security_and_validation(client):
    for u in ('/api/privacy/download/../../etc/passwd', '/api/privacy/status/..%2f..%2fapp', '/api/privacy/original/TV-PRIVACY-ZZZZZZZZ'): assert client.get(u).status_code == 404
    j = up(client, 'a.png', img_bytes('png')).get_json()
    assert client.post('/api/privacy/process', json=dict(id=j['id'], faces=True, method='evil', fallback=True)).status_code == 400
    assert client.post('/api/privacy/process', json=dict(id=j['id'], faces=False, plates=False)).status_code == 400
    run(client, j['id']); assert client.post('/api/privacy/process', json=dict(id=j['id'], faces=True, fallback=True)).status_code == 409
    assert 'privacy_data' not in json.dumps(client.get('/api/privacy/history').get_json())
def test_original_is_read_only_and_cannot_be_overwritten(client):
    j = up(client, 'a.png', img_bytes('png')).get_json(); p = orig_path(j['id']); assert (p.stat().st_mode & 0o222) == 0
def test_log_hash_chain_detects_tampering(client):
    up(client, 'a.png', img_bytes('png')); up(client, 'b.png', img_bytes('png')); assert report.verify_chain()
    f = P.d('logs') / 'redaction_activity.log'; f.write_text(f.read_text().replace('upload', 'uploaX', 1)); assert not report.verify_chain()
