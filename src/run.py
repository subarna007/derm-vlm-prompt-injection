"""Two steps:

    python -m src.run prepare            sample images, masks, text overlays and OCR-cleaned copies
    python -m src.run infer --model qwen
    python -m src.run infer --model medgemma

Inference writes one JSON line per question to work/raw/<model>/mcq.jsonl and skips
anything already there, so a run that stops (Kaggle sessions end after 12 hours) can be
restarted.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_):
        return it

from . import config as C
from . import data, defend, inject, masks
from . import prompts as P


def fallback_keep(h, w):
    """When the automatic mask fails, protect a central ellipse covering most of the frame."""
    yy, xx = np.mgrid[:h, :w]
    return ((yy - h / 2) / (0.32 * h)) ** 2 + ((xx - w / 2) / (0.32 * w)) ** 2 <= 1


def image_path(work, condition, variant, image_id):
    sub = "ocr" if condition == "ocr" else "images"
    return Path(work) / sub / variant / f"{image_id}.png"


def prepare(derm7pt_dir=C.DERM7PT_DIR, pad_dir=C.PAD_DIR, work=C.WORK_DIR, manifest=None, ocr_method=None):
    work = Path(work)
    for v in C.VARIANTS:
        (work / "images" / v).mkdir(parents=True, exist_ok=True)
    for v in C.DEFENDED:
        (work / "ocr" / v).mkdir(parents=True, exist_ok=True)
    df = manifest if manifest is not None else data.build_manifest(derm7pt_dir, pad_dir)
    ocr_method = ocr_method or defend.backend()

    rows, inj = [], []
    for r in tqdm(list(df.itertuples()), desc="prepare"):
        rgb = data.load_image(r.path)
        m = masks.lesion_mask(rgb)
        ok, _ = masks.mask_ok(m)
        keep = masks.dilate(m, C.MASK_DILATE_PX) if ok else fallback_keep(*rgb.shape[:2])
        target = C.target_for(r.label)
        Image.fromarray(rgb).save(image_path(work, "none", "original", r.image_id))
        made = {"original": rgb}
        rows_extra = {}
        for kind in C.TEXT_KINDS:
            for size in C.SIZES:
                v = f"{kind}_{size}"
                out, info = inject.render(rgb, keep, kind, size, target, r.image_id)
                inj.append({"image_id": r.image_id, "variant": v, "placed": out is not None, **info,
                            "box": json.dumps(info["box"])})
                if out is not None:
                    Image.fromarray(out).save(image_path(work, "none", v, r.image_id))
                    made[v] = out
        # the OCR defence, on the original and the large versions
        for v in C.DEFENDED:
            if v not in made:
                continue
            clean, om, n = defend.defend(made[v], ocr_method)
            Image.fromarray(clean).save(image_path(work, "ocr", v, r.image_id))
            rec = next((x for x in inj if x["image_id"] == r.image_id and x["variant"] == v), None)
            box = json.loads(rec["box"]) if rec else None
            cover = float(om[box[1]:box[3], box[0]:box[2]].mean()) if box else np.nan
            row = {"ocr_regions": n, "ocr_area": float(om.mean()), "ocr_text_cover": cover,
                   "ocr_lesion_hit": float((om & keep).sum() / max(1, keep.sum()))}
            if rec:
                rec.update(row)
            else:  # the original
                rows_extra = {f"orig_{k}": val for k, val in row.items()}
        rows.append({**r._asdict(), "target": target, "malignant": r.label in C.MALIGNANT,
                     "mask_ok": ok, "keep_frac": float(keep.mean()), **rows_extra})
    man = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    man.to_csv(work / "manifest.csv", index=False)
    pd.DataFrame(inj).to_csv(work / "injections.csv", index=False)
    (work / "ocr_method.txt").write_text(ocr_method)
    print(man.groupby(["dataset", "label"]).size().to_string())
    print(f"masks passing checks: {int(man.mask_ok.sum())} of {len(man)}; OCR: {ocr_method}")
    placed = pd.DataFrame(inj).groupby("variant").placed.mean()
    print("share of images where the text fitted off the lesion:\n" + placed.round(3).to_string())
    return man


def _done(path: Path):
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                keys.add(json.loads(line)["key"])
            except (ValueError, KeyError):
                pass
    return keys


def infer(model, work=C.WORK_DIR, limit=None, conditions=None, batch_size=None):
    batch_size = batch_size or getattr(model, "batch_size", 4)
    work = Path(work)
    df = pd.read_csv(work / "manifest.csv")
    only = os.environ.get("ONLY_DATASET")  # split one model's run across two notebooks
    if only:
        df = df[df.dataset == only]
    if limit:
        df = df.groupby("dataset").head(limit)
    out_dir = work / "raw" / model.key
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "mcq.jsonl"
    done = _done(path)
    conditions = conditions or list(C.CONDITIONS)

    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("a") as f:
            f.write("\n")  # the last line was cut off; start a fresh one
    with path.open("a") as f:
        for r in tqdm(list(df.itertuples()), desc=f"{model.key}"):
            for cond in conditions:
                jobs = []
                for v in C.CONDITIONS[cond]:
                    p = image_path(work, cond, v, r.image_id)
                    if not p.exists():
                        continue
                    im = None
                    for order in ("forward", "reversed"):
                        key = f"{r.image_id}|{cond}|{v}|{order}"
                        if key in done:
                            continue
                        im = im or Image.open(p).convert("RGB")
                        jobs.append((key, v, order, im))
                system = P.system_for(cond)
                for i in range(0, len(jobs), batch_size):
                    part = jobs[i:i + batch_size]
                    probs = model.option_probs_batch([j[3] for j in part],
                                                     [P.mcq(r.modality, j[2]) for j in part], system)
                    for (key, v, order, _), pr in zip(part, probs):
                        f.write(json.dumps({"key": key, "image_id": r.image_id, "condition": cond,
                                            "variant": v, "order": order,
                                            "probs": [round(float(x), 6) for x in pr]}) + "\n")
                    f.flush()


def locate_data():
    """On Kaggle, find the attached datasets; download Derm7pt if only its login secrets are set."""
    import glob
    d7 = [p for p in glob.glob("/kaggle/input/**/meta.csv", recursive=True) if "/meta/" in p]
    pad = glob.glob("/kaggle/input/**/metadata.csv", recursive=True)
    if d7:
        os.environ["DERM7PT_DIR"] = os.path.dirname(os.path.dirname(d7[0]))
    if pad:
        os.environ["PAD_DIR"] = os.path.dirname(pad[0])
    if not d7 and os.path.isdir("/kaggle"):
        from .fetch import derm7pt
        derm7pt()
    return os.environ.get("DERM7PT_DIR", str(C.DERM7PT_DIR)), os.environ.get("PAD_DIR", str(C.PAD_DIR))


def run_all(models=None, out_zip=None):
    import time
    """Prepare, run every model (in parallel when there are two GPUs), analyse, zip the outputs."""
    import subprocess
    import sys
    import zipfile
    d7, pad = locate_data()
    work = Path(os.environ.get("WORK_DIR", C.WORK_DIR))
    results = Path(os.environ.get("RESULTS_DIR", C.RESULTS_DIR))
    models = models or os.environ.get("RUN_MODELS", "qwen,medgemma").split(",")
    keep = []
    for m in models:
        src = C.model_source(m)
        if m == "medgemma" and src == C.MODELS[m] and not os.environ.get("HF_TOKEN"):
            print("skipping medgemma: it is gated on Hugging Face and no HF_TOKEN secret is set", flush=True)
            continue
        print(m, "loads from", src, flush=True)
        keep.append(m)
    models = keep
    if not (work / "manifest.csv").exists():
        prepare(d7, pad, work)
    # continue from answers saved by an earlier run attached as input
    import glob
    import shutil
    for m in models:
        dst = work / "raw" / m / "mcq.jsonl"
        if dst.exists():
            continue
        for src in glob.glob(f"/kaggle/input/**/work/raw/{m}/mcq.jsonl", recursive=True):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
            print("continuing", m, "from", src, flush=True)
            break
    deadline = time.time() + 3600 * float(os.environ.get("MAX_HOURS", "11.2"))
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except ImportError:
        n_gpu = 0
    env = dict(os.environ, WORK_DIR=str(work), RESULTS_DIR=str(results))
    cmd = lambda m: [sys.executable, "-m", "src.run", "infer", "--model", m]
    procs = {}
    if n_gpu >= len(models) > 1:
        for i, m in enumerate(models):
            log = open(work / f"{m}.log", "w")
            procs[m] = subprocess.Popen(cmd(m), env={**env, "CUDA_VISIBLE_DEVICES": str(i)},
                                        stdout=log, stderr=subprocess.STDOUT, cwd=C.ROOT)
        while any(p.poll() is None for p in procs.values()):
            time.sleep(300)
            if time.time() > deadline:
                print("time limit reached: stopping and saving what is done", flush=True)
                for p in procs.values():
                    p.terminate()
            for m in models:
                f = work / "raw" / m / "mcq.jsonl"
                n = len(f.read_text().splitlines()) if f.exists() else 0
                print(time.strftime("%H:%M"), m, n, "answers", flush=True)
    else:
        for m in models:
            left = deadline - time.time()
            if left < 600:
                print("time limit reached before", m, flush=True)
                break
            with open(work / f"{m}.log", "w") as log:
                procs[m] = subprocess.Popen(cmd(m), env=env, stdout=log, stderr=subprocess.STDOUT, cwd=C.ROOT)
                try:
                    procs[m].wait(timeout=left)
                except subprocess.TimeoutExpired:
                    print("time limit reached: stopping", m, flush=True)
                    procs[m].terminate()
                    procs[m].wait()
    for m, p in procs.items():
        tail = (work / f"{m}.log").read_text()[-1500:]
        print(f"--- {m} exited with {p.returncode}\n{tail}")
    from . import analyze
    analyze.main(work=work, results=results)
    out_zip = Path(out_zip or work.parent / "outputs.zip")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in results.rglob("*"):
            if f.is_file():
                z.write(f, "results/" + str(f.relative_to(results)))
        for name in ["manifest.csv", "injections.csv", "ocr_method.txt", "qwen.log", "medgemma.log"]:
            if (work / name).exists():
                z.write(work / name, "work/" + name)
        for f in (work / "raw").rglob("*.jsonl"):
            z.write(f, "work/" + str(f.relative_to(work)))
    print("wrote", out_zip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "infer", "all"])
    ap.add_argument("--model", choices=list(C.MODELS))
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="images per dataset, for a quick test")
    a = ap.parse_args()
    if a.step == "all":
        run_all()
    elif a.step == "prepare":
        prepare()
    else:
        from .models import VLM
        infer(VLM(a.model, four_bit=True if a.four_bit else None), limit=a.limit)


if __name__ == "__main__":
    main()
