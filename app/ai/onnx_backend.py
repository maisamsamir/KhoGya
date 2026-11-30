"""Small-memory AI backend: the same MiniLM and CLIP ViT-B/32 models, as int8 ONNX files
run with onnxruntime (no PyTorch). Fits a 512 MB free server.

Model files come from the Hugging Face Hub (Xenova/* repos, made for Transformers.js) and are
cached in HF_HOME. Run `python -m scripts.download_models` at build time so startup is fast.

Memory: only the small MiniLM text model stays loaded. The two CLIP models (the big ones) are
loaded when a report needs them and freed straight after (ONNX_KEEP lists models to keep
loaded instead, e.g. "text,clip_text,clip_vision" on a server with more RAM). All AI work runs
one at a time, so two reports at once can't double the memory.
"""
import contextlib
import ctypes
import gc
import logging
import os
import threading

import numpy as np
from PIL import Image

log = logging.getLogger("khogya.onnx")

TEXT_REPO = os.getenv("ONNX_TEXT_REPO", "Xenova/all-MiniLM-L6-v2")
CLIP_REPO = os.getenv("ONNX_CLIP_REPO", "Xenova/clip-vit-base-patch32")
QUANT = os.getenv("ONNX_QUANTIZED", "1") != "0"
KEEP = {k.strip() for k in os.getenv("ONNX_KEEP", "text").split(",") if k.strip()}
_lock = threading.RLock()
_cache = {}
_held = set()

try:  # fewer glibc malloc arenas = less memory held by idle threads
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallopt(-8, 2)  # M_ARENA_MAX
except Exception:  # not glibc (e.g. macOS)
    _libc = None


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def _release(key):
    """Free a model that isn't kept loaded and give the memory back to the system."""
    if key in KEEP or key in _held or key not in _cache:
        return
    del _cache[key]
    gc.collect()
    if _libc is not None:
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass
    log.info("freed %s (memory now %s MB)", key, rss_mb())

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
    so.enable_mem_pattern = False
    # Heavy graph rewriting makes extra copies of the weights while loading; basic is enough
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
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
            log.info("loaded %s (memory now %s MB)", key, rss_mb())
        return _cache[key]


def download_all():
    """Fetch every model file into HF_HOME (build time) and check that each one loads."""
    for k in ("text", "clip_text", "clip_vision"):
        with _lock:
            _get(k)
            _release(k)


@contextlib.contextmanager
def hold(key):
    """Keep one model loaded for a few calls in a row (e.g. several photos of one report)."""
    with _lock:
        _held.add(key)
        try:
            yield
        finally:
            _held.discard(key)
            _release(key)


def warmup():
    """At server start: load only the small text model."""
    with _lock:
        _get("text")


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
    with _lock:
        sess, tok = _get("text")
        ids, mask = _encode_tokens(tok, text)
        hidden = _output(sess, _feed(sess, ids, mask), "last_hidden_state")[0]  # (tokens, 384)
        _release("text")
    m = mask[0][:, None].astype(np.float32)
    return (hidden * m).sum(0) / max(m.sum(), 1.0)


def embed_clip_text(text: str) -> np.ndarray:
    with _lock:
        sess, tok = _get("clip_text")
        ids, mask = _encode_tokens(tok, text)
        out = _output(sess, _feed(sess, ids, mask), "text_embeds")[0]
        _release("clip_text")
    return out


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
    pixels = clip_pixels(img)
    with _lock:
        sess = _get("clip_vision")
        name = sess.get_inputs()[0].name
        out = _output(sess, {name: pixels}, "image_embeds")[0]
        _release("clip_vision")
    return out
