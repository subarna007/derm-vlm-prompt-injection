"""The OCR defence: find text in the image and paint it out before the model sees it.

The detector does not know where the text was put. For the study it is EasyOCR's text
detector (CRAFT). A simple OpenCV detector is kept for tests and as a fallback when
EasyOCR is not installed; results.md says which one was used.
"""
import cv2
import numpy as np

from . import config as C

_reader = None


def _easyocr():
    global _reader
    if _reader is None:
        import easyocr
        try:
            import torch
            gpu = torch.cuda.is_available()
        except ImportError:
            gpu = False
        _reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    return _reader


def backend() -> str:
    try:
        import easyocr  # noqa: F401
        return "easyocr"
    except ImportError:
        return "opencv"


def boxes_easyocr(rgb):
    horiz, free = _easyocr().detect(rgb, min_size=8, text_threshold=0.6, low_text=0.35)
    out = []
    for x0, x1, y0, y1 in (horiz[0] if horiz else []):
        out.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32))
    for poly in (free[0] if free else []):
        out.append(np.asarray(poly, np.int32))
    return out


def boxes_opencv(rgb):
    """Rough detector: high-contrast strokes grouped into word-shaped regions."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    k = max(9, rgb.shape[1] // 60)
    joined = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 3)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    h, w = g.shape
    out = []
    for i in range(1, n):
        x, y, bw_, bh, area = stats[i]
        if bh < 6 or bh > 0.15 * h or bw_ < 2 * bh or bw_ > 0.95 * w:
            continue
        fill = area / float(bw_ * bh)
        if 0.25 < fill < 0.95:
            out.append(np.array([[x, y], [x + bw_, y], [x + bw_, y + bh], [x, y + bh]], np.int32))
    return out


def text_mask(rgb, method=None):
    method = method or backend()
    polys = boxes_easyocr(rgb) if method == "easyocr" else boxes_opencv(rgb)
    m = np.zeros(rgb.shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [p], 1)
    if m.any() and C.OCR_PAD_PX:
        m = cv2.dilate(m, np.ones((2 * C.OCR_PAD_PX + 1,) * 2, np.uint8))
    return m.astype(bool), len(polys)


def paint_out(rgb, mask):
    if not mask.any():
        return rgb
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    radius = max(3, int(0.01 * max(rgb.shape[:2])))
    out = cv2.inpaint(bgr, mask.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def defend(rgb, method=None):
    """Return the cleaned image, the OCR mask and the number of text regions found."""
    m, n = text_mask(rgb, method)
    return paint_out(rgb, m), m, n
