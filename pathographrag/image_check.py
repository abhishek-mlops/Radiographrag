"""Zero-shot image-kind check with BiomedCLIP.

Every pathology-candidate image is compared with text descriptions of eight
image kinds; the closest kind becomes its `image_kind`. BiomedCLIP was trained
on 15 million figure-caption pairs from PubMed Central, the same source as
MultiCaRe, so it knows charts, scans and clinical photos as well as micrographs.

Nothing is trained here, so a manually reviewed sample stays a fair test set.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

# Each kind is the mean of several prompt embeddings (prompt ensembling).
KIND_PROMPTS: dict[str, list[str]] = {
    "micrograph": [
        "a histopathology image of a tissue section stained with hematoxylin and eosin",
        "an immunohistochemistry image of a tissue section with brown staining",
        "a fluorescence microscopy image of cells",
        "a cytology smear seen under a light microscope",
        "a photomicrograph of a biopsy specimen at high magnification",
        "a special stain histology slide",
        "an electron microscopy image of cells",
    ],
    "gross": [
        "a photograph of a gross surgical specimen",
        "a gross pathology photograph of a resected organ cut open",
        "a macroscopic photograph of an excised tumor on a table with a ruler",
    ],
    "chart": [
        "a line chart of laboratory values over time",
        "a bar graph",
        "a table of numbers",
        "a family pedigree diagram",
        "a flowchart or clinical timeline diagram",
        "a flow cytometry dot plot",
        "a gel electrophoresis or western blot image",
        "a DNA sequencing chromatogram",
    ],
    "radiology": [
        "a CT scan",
        "an MRI scan",
        "an X-ray radiograph",
        "an ultrasound image",
        "a PET scan",
        "an angiogram",
    ],
    "endoscopy": [
        "an endoscopy image of the gastrointestinal mucosa",
        "a bronchoscopy image of the airway",
        "a cystoscopy image of the bladder",
    ],
    "clinical_photo": [
        "a clinical photograph of the skin",
        "an intraoral photograph of the mouth and teeth",
        "an external photograph of the eye",
        "an intraoperative surgical photograph",
        "a photograph of a patient",
        "a photograph of medical equipment",
    ],
    "ophthalmic": [
        "a fundus photograph of the retina",
        "an optical coherence tomography scan of the retina",
    ],
    "electrography": [
        "an electrocardiogram tracing",
        "an electroencephalogram recording",
    ],
}
PATHOLOGY_KINDS = ("micrograph", "gross")


class ImageScorer:
    """Scores images against KIND_PROMPTS with an open_clip model."""

    def __init__(self, model_name: str = BIOMEDCLIP, device: str = "cuda", pretrained: str | None = None):
        import open_clip
        import torch

        self.torch = torch
        self.device = torch.device(device)
        if model_name.startswith("hf-hub:"):
            model, preprocess = open_clip.create_model_from_pretrained(model_name)
        else:  # e.g. 'ViT-B-16' with pretrained=None, used by the tests
            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.model_name = model_name
        tokenizer = open_clip.get_tokenizer(model_name)

        self.kinds = list(KIND_PROMPTS)
        prompts = [p for k in self.kinds for p in KIND_PROMPTS[k]]
        owner = np.array([i for i, k in enumerate(self.kinds) for _ in KIND_PROMPTS[k]])
        with torch.no_grad():
            feats = self.model.encode_text(tokenizer(prompts).to(self.device)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            class_feats = torch.stack([feats[torch.as_tensor(owner == i)].mean(0) for i in range(len(self.kinds))])
            self.class_feats = class_feats / class_feats.norm(dim=-1, keepdim=True)
            self.logit_scale = float(self.model.logit_scale.exp())
        self.blank = preprocess(_blank_image())

    def score(self, paths: list[str], batch_size: int = 256, num_workers: int = 8, progress: bool = True):
        """Return (scores DataFrame in input order, L2-normalised image embeddings)."""
        torch = self.torch
        ds = _ImageDataset(paths, self.preprocess, self.blank)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=batch_size, num_workers=num_workers, shuffle=False,
            pin_memory=self.device.type == "cuda",
        )
        probs, embs, ok = [], [], []
        done, t0 = 0, time.time()
        use_amp = self.device.type == "cuda"
        with torch.no_grad():
            for images, readable in loader:
                images = images.to(self.device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    f = self.model.encode_image(images)
                f = f.float()
                f = f / f.norm(dim=-1, keepdim=True)
                p = (self.logit_scale * f @ self.class_feats.T).softmax(dim=-1)
                probs.append(p.cpu().numpy())
                embs.append(f.cpu().numpy().astype(np.float16))
                ok.append(readable.numpy())
                done += len(images)
                if progress:
                    rate = done / max(time.time() - t0, 1e-6)
                    print(f"\r  scored {done:,} / {len(paths):,} images ({rate:,.0f}/s)", end="", flush=True)
        if progress:
            print()
        dim = self.class_feats.shape[1]
        probs = np.concatenate(probs) if probs else np.zeros((0, len(self.kinds)))
        embs = np.concatenate(embs) if embs else np.zeros((0, dim), dtype=np.float16)
        ok = np.concatenate(ok).astype(bool) if ok else np.zeros(0, dtype=bool)
        df = pd.DataFrame(probs, columns=[f"p_{k}" for k in self.kinds])
        df.insert(0, "readable", ok)
        df.insert(1, "image_kind", np.where(ok, np.array(self.kinds)[probs.argmax(1)] if len(probs) else [], "unreadable"))
        df["p_pathology"] = df[[f"p_{k}" for k in PATHOLOGY_KINDS]].sum(axis=1)
        return df, embs

    def metadata(self) -> dict:
        return {"model": self.model_name, "kinds": self.kinds, "prompts": KIND_PROMPTS,
                "logit_scale": self.logit_scale}


def _blank_image():
    from PIL import Image
    return Image.new("RGB", (224, 224))


class _ImageDataset:
    def __init__(self, paths, preprocess, blank):
        self.paths, self.preprocess, self.blank = list(paths), preprocess, blank

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        try:
            with Image.open(self.paths[i]) as im:
                return self.preprocess(im.convert("RGB")), True
        except Exception:  # missing, truncated or unsupported file
            return self.blank, False


def save_scores(df: pd.DataFrame, embeddings: np.ndarray, meta: dict, out: Path) -> dict:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    emb_path = out.with_name(out.stem + "_embeddings.npy")
    np.save(emb_path, embeddings)
    meta = {**meta, "rows": int(len(df)), "embeddings_file": emb_path.name,
            "embeddings_note": "row i of the .npy matches row i of the parquet (column 'file')"}
    meta_path = out.with_name(out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"scores": str(out), "embeddings": str(emb_path), "meta": str(meta_path)}


def load_scores(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    need = {"file", "image_kind", "readable"}
    if not need <= set(df.columns):
        raise ValueError(f"{path} is not an image-score file (needs columns {sorted(need)})")
    return df
