"""Small-memory AI backend: the same MiniLM and CLIP ViT-B/32 models, as int8 ONNX files
run with onnxruntime (no PyTorch). Fits a 512 MB free server.

Model files come from the Hugging Face Hub (Xenova/* repos, made for Transformers.js) and are
cached in HF_HOME. Run `python -m scripts.download_models` at build time so startup is fast.
"""
import logging
import os
import threading

import numpy as np
from PIL import Image

log = logging.getLogger("khogya.onnx")

TEXT_REPO = os.getenv("ONNX_TEXT_REPO", "Xenova/all-MiniLM-L6-v2")
CLIP_REPO = os.getenv("ONNX_CLIP_REPO", "Xenova/clip-vit-base-patch32")
QUANT = os.getenv("ONNX_QUANTIZED", "1") != "0"
_lock = threading.Lock()
_cache = {}

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _file(repo, name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name)


def _onnx_name(base):
    return f"onnx/{base}_quantized.onnx" if QUANT else f"onnx/{base}.onnx"


def _session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.getenv("ONNX_THREADS", "1"))
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False  # lower peak memory on the 512 MB free tier
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def _tokenizer(repo, max_len):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(_file(repo, "tokenizer.json"))
    tok.enable_truncation(max_len)
    tok.no_padding()
    return tok


def _get(key):
    with _lock:
        if key not in _cache:
            log.info("loading %s", key)
            if key == "text":
                _cache[key] = (_session(_file(TEXT_REPO, _onnx_name("model"))), _tokenizer(TEXT_REPO, 256))
            elif key == "clip_text":
                _cache[key] = (_session(_file(CLIP_REPO, _onnx_name("text_model"))), _tokenizer(CLIP_REPO, 77))
            elif key == "clip_vision":
                _cache[key] = _session(_file(CLIP_REPO, _onnx_name("vision_model")))
        return _cache[key]


def download_all():
    for k in ("text", "clip_text", "clip_vision"):
        _get(k)


def _feed(sess, ids, mask):
    names = {i.name for i in sess.get_inputs()}
    feed = {"input_ids": ids}
    if "attention_mask" in names:
        feed["attention_mask"] = mask
    if "token_type_ids" in names:
        feed["token_type_ids"] = np.zeros_like(ids)
    return feed


def _output(sess, feed, preferred):
    outs = [o.name for o in sess.get_outputs()]
    name = preferred if preferred in outs else outs[0]
    return sess.run([name], feed)[0]


def _encode_tokens(tok, text):
    enc = tok.encode(text or "")
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    return ids, mask


def embed_text(text: str) -> np.ndarray:
    sess, tok = _get("text")
    ids, mask = _encode_tokens(tok, text)
    hidden = _output(sess, _feed(sess, ids, mask), "last_hidden_state")[0]  # (tokens, 384)
    m = mask[0][:, None].astype(np.float32)
    return (hidden * m).sum(0) / max(m.sum(), 1.0)


def embed_clip_text(text: str) -> np.ndarray:
    sess, tok = _get("clip_text")
    ids, mask = _encode_tokens(tok, text)
    return _output(sess, _feed(sess, ids, mask), "text_embeds")[0]


def clip_pixels(img: Image.Image) -> np.ndarray:
    """CLIP preprocessing: shortest side to 224 (bicubic), centre crop 224, normalise."""
    img = img.convert("RGB")
    w, h = img.size
    s = 224 / min(w, h)
    img = img.resize((max(224, int(w * s)), max(224, int(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - 224) // 2, (h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    x = (np.asarray(img, dtype=np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def embed_image(img: Image.Image) -> np.ndarray:
    sess = _get("clip_vision")
    name = sess.get_inputs()[0].name
    return _output(sess, {name: clip_pixels(img)}, "image_embeds")[0]
