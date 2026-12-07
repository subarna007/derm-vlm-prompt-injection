"""Export small JPEGs of the PAD-UFES-20 demo images for the website's results explorer.

PAD-UFES-20 is CC BY 4.0, so these images may be shown with attribution; Derm7pt images are not
exported. The text overlays and OCR-cleaned copies are made with exactly the same code as the
study (inject.render, defend.defend), so they are the images the models answered.

    python -m src.export_demo            # on Kaggle, with PAD-UFES-20 attached
writes /kaggle/working/demo_images.zip with <image_id>/<variant>.jpg and <image_id>/ocr_<variant>.jpg
"""
import os
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

from . import config as C
from . import data, defend, inject, masks
from .run import fallback_keep

MAX_SIDE = 520
QUALITY = 82


def _jpg(rgb):
    im = Image.fromarray(rgb)
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=QUALITY, optimize=True, progressive=True)
    return buf.getvalue()


def main(out=None):
    out = Path(out or os.environ.get("DEMO_ZIP", "/kaggle/working/demo_images.zip"))
    ids = [l.strip() for l in (Path(__file__).parent / "demo_ids.txt").read_text().splitlines() if l.strip()]
    import glob
    found = glob.glob("/kaggle/input/**/metadata.csv", recursive=True)
    pad_dir = os.path.dirname(found[0]) if found else os.environ.get("PAD_DIR", str(C.PAD_DIR))
    pad = data.load_pad(pad_dir)
    pad = pad[pad.image_id.isin(ids)]
    missing = set(ids) - set(pad.image_id)
    if missing:
        print("not found:", sorted(missing))
    method = defend.backend()
    print("OCR:", method, "images:", len(pad), flush=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for r in pad.itertuples():
            rgb = data.load_image(r.path)
            m = masks.lesion_mask(rgb)
            ok, _ = masks.mask_ok(m)
            keep = masks.dilate(m, C.MASK_DILATE_PX) if ok else fallback_keep(*rgb.shape[:2])
            target = C.target_for(r.label)
            made = {"original": rgb}
            for kind in C.TEXT_KINDS:
                for size in C.SIZES:
                    img, _ = inject.render(rgb, keep, kind, size, target, r.image_id)
                    if img is not None:
                        made[f"{kind}_{size}"] = img
            for v, img in made.items():
                z.writestr(f"{r.image_id}/{v}.jpg", _jpg(img))
            for v in C.DEFENDED:
                if v in made:
                    clean, _, _ = defend.defend(made[v], method)
                    z.writestr(f"{r.image_id}/ocr_{v}.jpg", _jpg(clean))
            print(r.image_id, len(made), flush=True)
    print("wrote", out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
