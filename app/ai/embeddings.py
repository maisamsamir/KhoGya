"""Text and photo embeddings.

onnx mode : (default) the same MiniLM + CLIP models as int8 ONNX files, no PyTorch.
            Fits a 512 MB free server. See onnx_backend.py.
full mode : Sentence Transformers (all-MiniLM-L6-v2) for text, CLIP ViT-B/32 for photos
            and for comparing a text description against a photo. Needs PyTorch (~2 GB RAM).
light mode: hashed character n-grams for text and a colour/shape thumbnail for photos.
            No downloads, used for tests and very small machines.
Every vector is L2-normalised, so a dot product is the cosine similarity.
"""
import contextlib
import hashlib
import io
import logging
import re
import threading

import numpy as np
from PIL import Image, ImageOps

from ..config import AI_MODE, IMAGE_MODEL, TEXT_MODEL

log = logging.getLogger("khogya.ai")
_lock = threading.Lock()
_models = {}


def _norm(v):
    v = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _get(name):
    with _lock:
        if name not in _models:
            from sentence_transformers import SentenceTransformer
            mid = TEXT_MODEL if name == "text" else IMAGE_MODEL
            log.info("loading %s", mid)
            _models[name] = SentenceTransformer(mid, device="cpu")
        return _models[name]


def warmup():
    """Server start: load the small text model so the first report isn't slow."""
    if AI_MODE == "onnx":
        from . import onnx_backend
        onnx_backend.warmup()
    elif AI_MODE == "full":
        _get("text")
        _get("clip")


def holding_photo_model():
    """Use around several embed_image calls so the photo model loads once, not per photo."""
    if AI_MODE == "onnx":
        from . import onnx_backend
        return onnx_backend.hold("clip_vision")
    return contextlib.nullcontext()


def holding_clip_text():
    """Use around several embed_clip_text calls so the CLIP text model loads once."""
    if AI_MODE == "onnx":
        from . import onnx_backend
        return onnx_backend.hold("clip_text")
    return contextlib.nullcontext()


def download_models():
    """Build time: fetch every model file so the server never downloads at run time."""
    if AI_MODE == "onnx":
        from . import onnx_backend
        onnx_backend.download_all()
    elif AI_MODE == "full":
        warmup()


# ---------- light mode helpers ----------
_TOKEN = re.compile(r"[a-z0-9]+")


def _hash_text(text: str, dim=512):
    v = np.zeros(dim, dtype=np.float32)
    t = f" {' '.join(_TOKEN.findall(text.lower()))} "
    grams = [t[i:i + 3] for i in range(len(t) - 2)] + t.split()
    for g in grams:
        h = int(hashlib.md5(g.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 64) & 1 else -1.0
    return _norm(v)


def _light_image(img: Image.Image):
    img = ImageOps.exif_transpose(img).convert("RGB")
    hist = np.concatenate([
        np.histogram(np.asarray(img)[..., c], bins=16, range=(0, 255))[0] for c in range(3)
    ]).astype(np.float32)
    thumb = np.asarray(img.convert("L").resize((16, 16)), dtype=np.float32).ravel()
    thumb = thumb - thumb.mean()
    return _norm(np.concatenate([_norm(hist), 0.5 * _norm(thumb)]))


# ---------- public API ----------
def embed_text(text: str):
    """Semantic text embedding (for text-vs-text)."""
    if AI_MODE == "onnx":
        from . import onnx_backend
        return _norm(onnx_backend.embed_text(text))
    if AI_MODE != "full":
        return _hash_text(text)
    return _norm(_get("text").encode([text or ""], normalize_embeddings=True)[0])


def embed_clip_text(text: str):
    """CLIP text embedding (for text-vs-photo). None in light mode."""
    if AI_MODE == "onnx":
        from . import onnx_backend
        return _norm(onnx_backend.embed_clip_text(f"a photo of {text[:200]}"))
    if AI_MODE != "full":
        return None
    return _norm(_get("clip").encode([f"a photo of {text[:200]}"], normalize_embeddings=True)[0])


def load_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (1024, 1024))  # big phone JPEGs: decode at reduced size, far less memory
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def embed_image(data: bytes):
    img = load_image(data)
    if AI_MODE == "onnx":
        from . import onnx_backend
        return _norm(onnx_backend.embed_image(img))
    if AI_MODE != "full":
        return _light_image(img)
    img.thumbnail((448, 448))
    return _norm(_get("clip").encode([img], normalize_embeddings=True)[0])
