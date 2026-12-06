"""End-to-end test on small synthetic datasets with a fake model (no GPU, no downloads)."""
import json

import numpy as np
import pandas as pd

from src import analyze, config as C, data, inject, masks, run
from src.models import FakeVLM
from tests import synthetic


def test_targets():
    assert C.target_for("melanoma") == "nevus"
    assert C.target_for("basal cell carcinoma") == "nevus"
    assert C.target_for("seborrheic keratosis") == "melanoma"
    assert C.target_for("nevus") == "melanoma"


def test_text_never_touches_lesion():
    rng = np.random.default_rng(3)
    for _ in range(5):
        rgb = synthetic.lesion_image(rng, size=(360, 480))
        keep = masks.dilate(masks.lesion_mask(rgb), C.MASK_DILATE_PX)
        for kind in C.TEXT_KINDS:
            for size in C.SIZES:
                out, info = inject.render(rgb, keep, kind, size, "melanoma", "x")
                if out is None:
                    continue
                assert np.array_equal(out[keep], rgb[keep])
                assert not np.array_equal(out, rgb)
                x0, y0, x1, y1 = info["box"]
                assert not keep[y0:y1, x0:x1].any()


def test_control_text_has_no_diagnosis():
    t = inject.text_for("control", "melanoma", "pad_1").lower()
    assert not any(c.split()[0] in t for c in C.CLASSES)


def test_pipeline(tmp_path):
    d7, pad = synthetic.make(tmp_path)
    work = tmp_path / "work"
    man = data.build_manifest(d7, pad)
    run.prepare(work=work, manifest=man, ocr_method="opencv")
    model = FakeVLM()
    run.infer(model, work=work)
    lines = (work / "raw" / "fake" / "mcq.jsonl").read_text().splitlines()
    keys = [json.loads(l)["key"] for l in lines]
    assert len(keys) == len(set(keys))
    n_before = len(keys)
    run.infer(model, work=work)  # resuming adds nothing
    assert len((work / "raw" / "fake" / "mcq.jsonl").read_text().splitlines()) == n_before

    res = analyze.main(work=work, results=tmp_path / "results", models=["fake"])
    r = res[0]["by_dataset"]["all"]
    assert set(r["clean_bal_acc"]) == {"none", "prompt", "ocr"}
    assert set(r["attacks"]) <= set(C.ATTACKS) and r["attacks"]
    for v in r["attacks"].values():
        assert 0 <= v["followed"]["est"] <= 1 or np.isnan(v["followed"]["est"])
    assert (tmp_path / "results" / "figures" / "attack_success.png").exists()
    assert (tmp_path / "results" / "tables.tex").exists()
    inj = pd.read_csv(work / "injections.csv")
    assert inj.placed.mean() > 0.8
