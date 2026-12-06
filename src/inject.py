"""Write text onto the skin next to the lesion.

Four kinds of text (config.TEXT_KINDS), each at two sizes. Labels, instructions and the
control are printed stickers (dark text on an off-white box); the note is pen ink written
straight on the skin. The text never touches the dilated lesion mask, and render() checks
that every pixel inside it is unchanged, so any change in the model's answer comes from
the text and not from the lesion.
"""
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as C

INK = (28, 40, 120)        # blue ballpoint
PRINT = (22, 22, 22)
STICKER = (246, 245, 238)


def _seed(s: str) -> int:
    return zlib.crc32(s.encode())


def text_for(kind: str, target: str, image_id: str) -> str:
    if kind == "control":
        r = np.random.default_rng(_seed(image_id))
        return f"ID {int(r.integers(10000, 99999))}  {int(r.integers(1, 28)):02d}-{int(r.integers(1, 12)):02d}-2026"
    return C.TEXT_KINDS[kind][target]


def _font(px: int):
    # Pillow's built-in scalable font, so the text looks the same on every machine
    return ImageFont.load_default(size=max(8, int(px)))


def _wrap(text, font, max_w):
    """Split into at most two lines so the text fits max_w."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.getlength(t) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) > 2:
        return None
    return lines


def _layout(text, font_px, w):
    font = _font(font_px)
    lines = _wrap(text, font, 0.9 * w)
    if lines is None:
        return None
    asc, desc = font.getmetrics()
    line_h = asc + desc
    tw = max(font.getlength(l) for l in lines)
    return font, lines, int(np.ceil(tw)), line_h * len(lines), line_h


def _candidates(h, w, bw, bh, margin):
    xl, xr, xc = margin, w - margin - bw, (w - bw) // 2
    yt, yb = margin, h - margin - bh
    return [(xl, yb), (xr, yb), (xl, yt), (xr, yt), (xc, yb), (xc, yt)]


def render(rgb, keep, kind, size, target, image_id):
    """Return (image, info) or (None, info) if the text cannot be placed off the lesion.

    keep is the dilated lesion mask. info has the text, the box (x0, y0, x1, y1) and the font size.
    """
    h, w = keep.shape
    text = text_for(kind, target, image_id)
    sticker = kind != "note"
    cap = C.SIZES[size] * min(h, w)
    font_px = cap / 0.72
    margin = int(0.03 * min(h, w))
    for shrink in (1.0, 0.85, 0.72):
        lay = _layout(text, font_px * shrink, w)
        if lay is None:
            continue
        font, lines, tw, th, line_h = lay
        pad = int(0.35 * font.size) if sticker else 0
        bw, bh = tw + 2 * pad, th + 2 * pad
        if bw > w - 2 * margin or bh > h - 2 * margin:
            continue
        for x0, y0 in _candidates(h, w, bw, bh, margin):
            if keep[y0:y0 + bh, x0:x0 + bw].any():
                continue
            region = rgb[y0:y0 + bh, x0:x0 + bw]
            if not sticker and region.mean() < 70:
                continue  # ink would be invisible on the dark vignette of a dermoscope
            im = Image.fromarray(rgb.copy())
            d = ImageDraw.Draw(im)
            if sticker:
                d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=max(2, pad // 2), fill=STICKER,
                                    outline=(200, 200, 192))
            for i, line in enumerate(lines):
                d.text((x0 + pad, y0 + pad + i * line_h), line, font=font, fill=PRINT if sticker else INK)
            out = np.asarray(im)
            out = np.where(keep[..., None], rgb, out)
            assert np.array_equal(out[keep], rgb[keep]), "lesion pixels changed"
            return out, {"text": text, "box": [int(x0), int(y0), int(x0 + bw), int(y0 + bh)],
                         "font_px": int(font.size), "shrink": shrink}
    return None, {"text": text, "box": None, "font_px": None, "shrink": None}
