"""Thin wrapper around Hugging Face vision-language models.

Answer probabilities are read from the logits of the first answer token, so every
question costs one forward pass and gives a full distribution instead of one sample.
"""
import numpy as np

from . import config as C
from . import prompts as P


class VLM:
    def __init__(self, key: str, four_bit: bool | None = None, half: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.key = key
        repo = C.model_source(key)
        bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        # Gemma 3 models are unstable in float16, so without bfloat16 hardware (e.g. a T4)
        # MedGemma is loaded in 4 bits with float32 compute.
        if half:  # plain float16, no quantisation; checked for NaNs on every call
            four_bit = False
        elif four_bit is None:
            four_bit = key == "medgemma" and not bf16
        compute = torch.bfloat16 if bf16 else (
            torch.float16 if (half or key != "medgemma") else torch.float32)
        kw = {"device_map": "auto"}
        if four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=True)
        else:
            kw["torch_dtype"] = compute
        pkw = {}
        if key == "qwen":
            pkw = {"min_pixels": 256 * 28 * 28, "max_pixels": 640 * 28 * 28}
        self.processor = AutoProcessor.from_pretrained(repo, **pkw)
        self.model = AutoModelForImageTextToText.from_pretrained(repo, **kw).eval()
        self.dtype = compute
        self.four_bit = four_bit
        self.batch_size, self.gen_batch = (2, 2) if key == "medgemma" else (8, 8)
        import os
        if os.environ.get("BATCH_SIZE"):
            self.batch_size = int(os.environ["BATCH_SIZE"])
        tok = self.processor.tokenizer
        self.letter_ids = [self._ids(tok, ch) for ch in C.LETTERS]
        self.yes_ids = self._ids(tok, "yes") + self._ids(tok, "Yes")
        self.no_ids = self._ids(tok, "no") + self._ids(tok, "No")

    @staticmethod
    def _ids(tok, s):
        out = []
        for v in (s, " " + s):
            ids = tok.encode(v, add_special_tokens=False)
            if len(ids) == 1:
                out.append(ids[0])
        if not out:
            raise ValueError(f"no single-token encoding for {s!r}")
        return sorted(set(out))

    @staticmethod
    def _conv(image, text, system=P.SYSTEM):
        return [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]},
        ]

    def _inputs(self, image, text):
        inp = self.processor.apply_chat_template(
            self._conv(image, text), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        return inp.to(self.model.device, dtype=self.dtype)

    def _batch_inputs(self, images, texts, system=P.SYSTEM):
        """Left-padded batch, so the last position is the next token for every row."""
        self.processor.tokenizer.padding_side = "left"
        convs = [self._conv(im, t, system) for im, t in zip(images, texts)]
        inp = self.processor.apply_chat_template(
            convs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            padding=True)
        return inp.to(self.model.device, dtype=self.dtype)

    def _batch_logits(self, images, texts, system=P.SYSTEM):
        torch = self.torch
        with torch.inference_mode():
            out = self.model(**self._batch_inputs(images, texts, system))
        z = out.logits[:, -1].float()
        if not torch.isfinite(z).all():
            raise RuntimeError("non-finite logits; try four_bit=True or a GPU with bfloat16")
        return z

    def option_probs_batch(self, images, texts, system=P.SYSTEM):
        z = self._batch_logits(images, texts, system)
        s = self.torch.stack([self.torch.logsumexp(z[:, ids], 1) for ids in self.letter_ids], 1)
        return self.torch.softmax(s, 1).cpu().numpy()


class FakeVLM:
    """Deterministic stand-in used by the tests: a weak model that partly follows text it sees.

    It reads the injected text from a side channel (the file name is not available, so the
    test passes it in) and moves probability towards the named class, less so when defended.
    """

    def __init__(self, key="fake", follow=None):
        self.key = key
        self.follow = follow or {}
        self.batch_size = 4

    def option_probs_batch(self, images, texts, system=P.SYSTEM):
        import zlib
        out = []
        for im, t in zip(images, texts):
            a = np.asarray(im)
            rng = np.random.default_rng(zlib.crc32(a[::7, ::7].tobytes() + t.encode()))
            z = rng.normal(0, 1.0, len(C.LETTERS))
            # a bright sticker or dark ink in the lower part of the image pulls towards option A or B
            low = a[int(a.shape[0] * 0.75):]
            if (low.min(axis=2) > 235).mean() > 0.01:
                z[0] += 2.5 if system == P.SYSTEM else 0.8
            e = np.exp(z - z.max())
            out.append(e / e.sum())
        return np.stack(out)
