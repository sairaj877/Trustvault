MODEL = "yolo11n.pt"      # small model, usable on a CPU; downloads on first run
TRACKER = "bytetrack.yaml"
TARGET_FPS = 3            # frames analysed per second of video
MAX_SECONDS = 20          # longer videos are cut here
MAX_FRAME_SIZE = 640
IMG_SIZE = 416
CONFIDENCE = 0.35
IMAGE_SIZE = 640
IMAGE_CONFIDENCE = 0.20
# COCO ids: person, bicycle, car, motorcycle, bus, truck, and animals
CLASSES = [0, 1, 2, 3, 5, 7, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
MIN_TRACK_POINTS = 5      # shorter tracks are treated as noise
