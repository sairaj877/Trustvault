import cv2
GRID = {'pixelate': {'low': 12, 'medium': 8, 'high': 5}, 'strong': {'low': 6, 'medium': 4, 'high': 3}}
def _pix(roi, cells):
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (cells, max(1, int(cells * h / w))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
def apply(img, box, method, intensity, margin=0.25):
    """Redacts one region in place. `margin` is caller-controlled to avoid enlarging unrelated areas."""
    H, W = img.shape[:2]; x, y, w, h = box
    x0, y0 = max(0, int(x - w * margin)), max(0, int(y - h * margin))
    x1, y1 = min(W, int(x + w * (1 + margin))), min(H, int(y + h * (1 + margin)))
    if x1 - x0 < 2 or y1 - y0 < 2: return
    roi = img[y0:y1, x0:x1]; lvl = {'low': 1, 'medium': 2, 'high': 3}[intensity]
    k = (int(max(roi.shape[:2]) * 0.15 * lvl) | 1)
    if method == 'gaussian': roi[:] = cv2.GaussianBlur(roi, (max(3, k), max(3, k)), 0)
    elif method == 'pixelate': roi[:] = _pix(roi, GRID['pixelate'][intensity])
    else: roi[:] = cv2.GaussianBlur(_pix(roi, GRID['strong'][intensity]), (max(3, k), max(3, k)), 0)
