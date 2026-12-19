from pathlib import Path
DATA = Path('privacy_data')
MODELS = Path(__file__).parent / 'models'
FACE_MODEL = MODELS / 'face_detection_yunet_2023mar.onnx'
PLATE_MODEL = MODELS / 'license_plate.pt'
def setup(data_dir=None):
    global DATA
    if data_dir: DATA = Path(data_dir)
    for n in ('Original_Evidence', 'Privacy_Protected', 'Redaction_Reports', 'logs'): (DATA / n).mkdir(parents=True, exist_ok=True)
def d(name): return DATA / name
