"""Downloads the OpenCV YuNet face model (MIT licence, opencv_zoo)."""
import urllib.request, pathlib
u = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
d = pathlib.Path(__file__).parent / 'models'; d.mkdir(exist_ok=True)
urllib.request.urlretrieve(u, d / 'face_detection_yunet_2023mar.onnx'); print('Saved to', d)
import hashlib
h=hashlib.sha256((d / 'face_detection_yunet_2023mar.onnx').read_bytes()).hexdigest()
assert h=='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4', 'Download is not the real model (got a pointer file?). Hash: '+h
print('Model verified (SHA-256 OK)')
