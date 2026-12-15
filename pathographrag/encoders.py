"""Step 6: image, caption and text-chunk encoders.

Image-text models (one shared space for images and captions):
    quiltnet    wisdomik/QuiltNet-B-32 (open_clip; open weights; default)
    plip        vinid/plip (transformers CLIP; open weights)
    biomedclip  microsoft/BiomedCLIP (open_clip; the model step 1 used; a general biomedical baseline)
    conch       MahmoodLab/CONCH (gated: needs approved Hugging Face access and the `conch` package)
Text-chunk model:
    medcpt      ncbi/MedCPT-Article-Encoder (CLS embedding of [title, text], 512 tokens)
    toy         numpy-only stand-ins for tests (`toy` for both), no download

Every embedding is L2-normalised and stored as float16, so cosine similarity is a dot product and the
vectors can go straight into a cosine vector index. Unreadable images get a zero vector and ok=False.
"""
from __future__ import annotations

import hashlib
import os
import re
import time

import numpy as np

IMAGE_MODELS = {
    "quiltnet": {"kind": "open_clip", "name": "hf-hub:wisdomik/QuiltNet-B-32"},
    "plip": {"kind": "hf_clip", "name": "vinid/plip"},
    "biomedclip": {"kind": "open_clip", "name": "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"},
    "conch": {"kind": "conch", "name": "conch_ViT-B-16", "hub": "hf_hub:MahmoodLab/conch"},
    "toy": {"kind": "toy", "name": "toy"},
}
TEXT_MODELS = {
    "medcpt": {"kind": "medcpt", "name": "ncbi/MedCPT-Article-Encoder"},
    "toy": {"kind": "toy", "name": "toy"},
}


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def _progress(label, done, total, t0):
    rate = done / max(time.time() - t0, 1e-6)
    print(f"\r  {label}: {done:,} / {total:,} ({rate:,.0f}/s)", end="", flush=True)


class _ImageDataset:
    def __init__(self, paths, preprocess, size=224):
        self.paths, self.preprocess, self.size = list(paths), preprocess, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        try:
            with Image.open(self.paths[i]) as im:
                return self.preprocess(im.convert("RGB")), True
        except Exception:                                   # missing, truncated or unsupported
            return self.preprocess(Image.new("RGB", (self.size, self.size))), False


# ---------------------------------------------------------------------------
# Image-text encoders
# ---------------------------------------------------------------------------
class ImageTextEncoder:
    """encode_images(paths) -> (embeddings float16 [n, d], ok bool [n]); encode_texts(texts) -> float16 [n, d]."""

    def __init__(self, model: str = "quiltnet", device: str = "cuda", hf_token: str | None = None):
        if model not in IMAGE_MODELS:
            raise ValueError(f"unknown image model {model}; choose from {', '.join(IMAGE_MODELS)}")
        self.key, self.spec = model, IMAGE_MODELS[model]
        self.kind = self.spec["kind"]
        self.device_name = device
        hf_token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if self.kind == "toy":
            self.dim = 64
            rng = np.random.default_rng(0)
            self._proj = rng.standard_normal((8 * 8 * 3, self.dim)).astype(np.float32)
            return
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.kind == "open_clip":
            import open_clip
            model_, preprocess = open_clip.create_model_from_pretrained(self.spec["name"])
            self.tokenizer = open_clip.get_tokenizer(self.spec["name"])
            self.preprocess = preprocess
            self.model = model_.to(self.device).eval()
        elif self.kind == "hf_clip":
            from transformers import CLIPModel, CLIPProcessor
            self.processor = CLIPProcessor.from_pretrained(self.spec["name"])
            self.model = CLIPModel.from_pretrained(self.spec["name"]).to(self.device).eval()
            self.preprocess = lambda im: self.processor(images=im, return_tensors="pt")["pixel_values"][0]
        elif self.kind == "conch":
            try:
                from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
            except ImportError as exc:
                raise ImportError("CONCH needs its package: pip install git+https://github.com/Mahmoodlab/CONCH.git"
                                  ) from exc
            model_, preprocess = create_model_from_pretrained(self.spec["name"], self.spec["hub"],
                                                              hf_auth_token=hf_token)
            self._conch_tokenize, self._conch_tokenizer = tokenize, get_tokenizer()
            self.preprocess = preprocess
            self.model = model_.to(self.device).eval()
        self.dim = int(self.encode_texts(["test"], progress=False).shape[1])

    # -- images -------------------------------------------------------------
    def encode_images(self, paths, batch_size: int = 256, num_workers: int = 8, progress: bool = True):
        if self.kind == "toy":
            return self._toy_images(paths)
        torch = self.torch
        loader = torch.utils.data.DataLoader(_ImageDataset(paths, self.preprocess), batch_size=batch_size,
                                             num_workers=num_workers, shuffle=False,
                                             pin_memory=self.device.type == "cuda")
        embs, oks, t0, done = [], [], time.time(), 0
        amp = self.device.type == "cuda"
        with torch.no_grad():
            for images, ok in loader:
                images = images.to(self.device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    if self.kind == "open_clip":
                        f = self.model.encode_image(images)
                    elif self.kind == "hf_clip":
                        f = self.model.get_image_features(pixel_values=images)
                    else:
                        f = self.model.encode_image(images, proj_contrast=True, normalize=False)
                embs.append(f.float().cpu().numpy())
                oks.append(ok.numpy())
                done += len(images)
                if progress:
                    _progress("images", done, len(paths), t0)
        if progress:
            print()
        if not embs:
            return np.zeros((0, self.dim), np.float16), np.zeros(0, bool)
        ok = np.concatenate(oks).astype(bool)
        e = l2norm(np.concatenate(embs))
        e[~ok] = 0
        return e.astype(np.float16), ok

    def _toy_images(self, paths):
        from PIL import Image
        out, ok = np.zeros((len(paths), self.dim), np.float32), np.zeros(len(paths), bool)
        for i, p in enumerate(paths):
            try:
                with Image.open(p) as im:
                    a = np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32).reshape(-1) / 255.0
                out[i], ok[i] = (a - a.mean()) @ self._proj, True
            except Exception:
                pass
        return l2norm(out).astype(np.float16), ok

    # -- texts --------------------------------------------------------------
    def encode_texts(self, texts, batch_size: int = 256, progress: bool = True) -> np.ndarray:
        texts = [str(t or "") for t in texts]
        if self.kind == "toy":
            return _toy_texts(texts, self.dim)
        torch = self.torch
        out, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                if self.kind == "open_clip":
                    f = self.model.encode_text(self.tokenizer(batch).to(self.device))
                elif self.kind == "hf_clip":
                    enc = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True,
                                         max_length=77).to(self.device)
                    f = self.model.get_text_features(**enc)
                else:
                    tokens = self._conch_tokenize(texts=batch, tokenizer=self._conch_tokenizer).to(self.device)
                    f = self.model.encode_text(tokens)
                out.append(f.float().cpu().numpy())
                if progress:
                    _progress("captions", min(i + batch_size, len(texts)), len(texts), t0)
        if progress and texts:
            print()
        return l2norm(np.concatenate(out)).astype(np.float16) if out else np.zeros((0, 0), np.float16)

    def metadata(self) -> dict:
        return {"model": self.key, "name": self.spec["name"], "dim": self.dim}


# ---------------------------------------------------------------------------
# Text-chunk encoder
# ---------------------------------------------------------------------------
class ChunkEncoder:
    """MedCPT article encoder: CLS embedding of [title, text]."""

    def __init__(self, model: str = "medcpt", device: str = "cuda", max_length: int = 512):
        if model not in TEXT_MODELS:
            raise ValueError(f"unknown text model {model}; choose from {', '.join(TEXT_MODELS)}")
        self.key, self.spec = model, TEXT_MODELS[model]
        self.max_length = max_length
        if self.spec["kind"] == "toy":
            self.dim = 64
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["name"])
        self.model = AutoModel.from_pretrained(self.spec["name"]).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts, titles=None, batch_size: int = 64, progress: bool = True) -> np.ndarray:
        texts = [str(t or "") for t in texts]
        titles = [str(t or "") for t in (titles if titles is not None else [""] * len(texts))]
        if self.spec["kind"] == "toy":
            return _toy_texts([f"{a} {b}" for a, b in zip(titles, texts)], self.dim)
        torch = self.torch
        order = np.argsort([len(t) for t in texts])            # similar lengths together: less padding
        out = np.zeros((len(texts), self.dim), np.float32)
        t0 = time.time()
        amp = self.device.type == "cuda"
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                idx = order[i:i + batch_size]
                enc = self.tokenizer([[titles[j], texts[j]] for j in idx], truncation=True, padding=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    cls = self.model(**enc).last_hidden_state[:, 0, :]
                out[idx] = cls.float().cpu().numpy()
                if progress:
                    _progress("chunks", min(i + batch_size, len(texts)), len(texts), t0)
        if progress and texts:
            print()
        return l2norm(out).astype(np.float16)

    def metadata(self) -> dict:
        return {"model": self.key, "name": self.spec["name"], "dim": self.dim, "max_length": self.max_length}


def _toy_texts(texts, dim):
    """Hashed bag of words: texts sharing words get similar vectors (enough to test the plumbing)."""
    out = np.zeros((len(texts), dim), np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            h = int(hashlib.md5(w.encode()).hexdigest()[:8], 16)
            out[i, h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    return l2norm(out).astype(np.float16)


# ---------------------------------------------------------------------------
# Sanity checks on the embeddings (cheap; numpy only)
# ---------------------------------------------------------------------------
def cross_modal_recall(img: np.ndarray, txt: np.ndarray, ks=(1, 5, 10)) -> dict:
    """Image i should retrieve caption i among all captions in the sample. Returns recall@k, median rank
    and the chance level (k / n)."""
    n = len(img)
    if not n:
        return {}
    sims = img.astype(np.float32) @ txt.astype(np.float32).T
    rank = (sims > sims[np.arange(n), np.arange(n)][:, None]).sum(1) + 1
    out = {f"R@{k}": float((rank <= k).mean()) for k in ks}
    out.update({"median_rank": float(np.median(rank)), "n": n, "chance@1": 1 / n})
    return out


def neighbour_agreement(emb: np.ndarray, labels, k: int = 10, groups=None) -> dict:
    """Share of each item's k nearest neighbours with the same label (excluding itself and, if `groups`
    is given, items of the same group), against the share expected by chance."""
    labels = np.asarray(labels)
    n = len(labels)
    if n < 3:
        return {}
    e = emb.astype(np.float32)
    sims = e @ e.T
    np.fill_diagonal(sims, -np.inf)
    if groups is not None:
        g = np.asarray(groups)
        sims[g[:, None] == g[None, :]] = -np.inf
    k = min(k, n - 1)
    nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    valid = np.isfinite(np.take_along_axis(sims, nn, axis=1))
    same = (labels[nn] == labels[:, None]) & valid
    agree = same.sum() / max(valid.sum(), 1)
    _, counts = np.unique(labels, return_counts=True)
    chance = float(((counts / n) ** 2).sum())
    return {"agreement": float(agree), "chance": chance, "k": k, "n": n}


def near_duplicates(query: np.ndarray, index: np.ndarray, threshold: float = 0.97, block: int = 4096):
    """For each query vector, the best cosine similarity in `index` and its position."""
    best = np.full(len(query), -1.0, np.float32)
    arg = np.full(len(query), -1, np.int64)
    if not len(query) or not len(index):
        return best, arg
    idx = index.astype(np.float32)
    for i in range(0, len(query), block):
        s = query[i:i + block].astype(np.float32) @ idx.T
        arg[i:i + block] = s.argmax(1)
        best[i:i + block] = s.max(1)
    return best, arg
