"""Photo storage: a local folder in dev, a private Supabase Storage bucket in production.

Photos are never served publicly. The app streams them through /photo/{id}
after checking that the viewer is allowed to see them.
"""
import uuid

import httpx

from . import config


def _ext(content_type: str) -> str:
    return {"image/png": "png", "image/webp": "webp", "image/gif": "gif"}.get(content_type, "jpg")


def save(data: bytes, content_type: str) -> str:
    key = f"{uuid.uuid4().hex}.{_ext(content_type)}"
    if config.STORAGE_BACKEND == "supabase":
        r = httpx.post(
            f"{config.SUPABASE_URL}/storage/v1/object/{config.SUPABASE_BUCKET}/{key}",
            content=data,
            headers={"Authorization": f"Bearer {config.SUPABASE_SERVICE_KEY}",
                     "apikey": config.SUPABASE_SERVICE_KEY,
                     "Content-Type": content_type, "x-upsert": "false"},
            timeout=30,
        )
        r.raise_for_status()
    else:
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (config.UPLOAD_DIR / key).write_bytes(data)
    return key


def load(key: str) -> bytes:
    if config.STORAGE_BACKEND == "supabase":
        r = httpx.get(
            f"{config.SUPABASE_URL}/storage/v1/object/authenticated/{config.SUPABASE_BUCKET}/{key}",
            headers={"Authorization": f"Bearer {config.SUPABASE_SERVICE_KEY}", "apikey": config.SUPABASE_SERVICE_KEY},
            timeout=30,
        )
        r.raise_for_status()
        return r.content
    return (config.UPLOAD_DIR / key).read_bytes()


def ensure_bucket():
    """Create the private bucket on first start if it doesn't exist."""
    if config.STORAGE_BACKEND != "supabase":
        return
    h = {"Authorization": f"Bearer {config.SUPABASE_SERVICE_KEY}", "apikey": config.SUPABASE_SERVICE_KEY}
    r = httpx.get(f"{config.SUPABASE_URL}/storage/v1/bucket/{config.SUPABASE_BUCKET}", headers=h, timeout=15)
    if r.status_code == 200:
        return
    httpx.post(f"{config.SUPABASE_URL}/storage/v1/bucket", headers=h, timeout=15,
               json={"id": config.SUPABASE_BUCKET, "name": config.SUPABASE_BUCKET, "public": False})
