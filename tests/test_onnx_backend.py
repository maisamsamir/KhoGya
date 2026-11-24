"""Exercises the ONNX code path with tiny stand-in models laid out like the Xenova repos.
Set FAKE_HUB=/path/with/{text,clip}/... to run; skipped otherwise."""
import io
import os

import numpy as np
import pytest
from PIL import Image

FAKE = os.getenv("FAKE_HUB")
pytestmark = pytest.mark.skipif(not FAKE, reason="FAKE_HUB not set")


def test_onnx_embeddings(monkeypatch):
    from app.ai import embeddings, onnx_backend
    monkeypatch.setattr(onnx_backend, "QUANT", False)
    monkeypatch.setattr(onnx_backend, "_file", lambda repo, name: os.path.join(FAKE, "text" if "MiniLM" in repo else "clip", name))
    monkeypatch.setattr(embeddings, "AI_MODE", "onnx")
    onnx_backend._cache.clear()
    t = embeddings.embed_text("blue steel bottle with nust sticker")
    assert t.shape == (32,) and abs(np.linalg.norm(t) - 1) < 1e-4
    c = embeddings.embed_clip_text("blue bottle")
    assert c.shape == (16,)
    b = io.BytesIO(); Image.new("RGB", (640, 300), (10, 40, 200)).save(b, "JPEG")
    v = embeddings.embed_image(b.getvalue())
    assert v.shape == (16,) and abs(np.linalg.norm(v) - 1) < 1e-4
    px = onnx_backend.clip_pixels(Image.new("RGB", (300, 640)))
    assert px.shape == (1, 3, 224, 224)
