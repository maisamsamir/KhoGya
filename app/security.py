"""Security hardening: response headers on every page, and brute-force protection for sign-in.

Both work on a single free server with no extra services: the attempt counters live in memory,
so they reset when the server restarts (the per-account lock in the database still applies).
"""
import math
import threading
import time

from . import config


# ------------------------------------------------------------------ headers
# Everything the pages load comes from this site: /static CSS and JS, /photo images, and
# blob: previews of photos picked in the report form. style="..." attributes are used for
# bar widths, so only attribute styles are allowed inline; <style> and <script> must be files.
CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self'",
    "style-src-attr 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self'",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])

HEADERS = {
    "content-security-policy": CSP,
    "x-frame-options": "DENY",
    "x-content-type-options": "nosniff",
    "referrer-policy": "strict-origin-when-cross-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=(), browsing-topics=()",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "x-permitted-cross-domain-policies": "none",
}
HSTS = "max-age=31536000; includeSubDomains"


class SecurityHeadersMiddleware:
    """Adds the security headers to every HTTP response (pages, redirects, static files, errors)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        https = scope.get("scheme") == "https" or config.COOKIE_SECURE

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {k.lower() for k, _ in headers}
                extra = dict(HEADERS)
                if https:
                    extra["strict-transport-security"] = HSTS
                for k, v in extra.items():
                    if k.encode() not in present:
                        headers.append((k.encode(), v.encode()))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


# ------------------------------------------------------------------ client address
def client_ip(request) -> str:
    """The visitor's address. On Render the app sits behind Cloudflare, which sets
    CF-Connecting-IP / True-Client-IP itself (a visitor can't fake them through it).
    X-Forwarded-For is not used: its first entry is whatever the visitor sent."""
    for h in config.CLIENT_IP_HEADERS:
        v = request.headers.get(h, "").split(",")[0].strip()
        if v:
            return v[:64]
    return request.client.host if request.client else "unknown"


# ------------------------------------------------------------------ attempt limiter
class Limiter:
    """Counts failed attempts per key. Once a key has `free` failures, each further failure
    blocks it for base, 2*base, 4*base ... up to `cap` seconds. Counts are
    forgotten `window` seconds after the last failure, and a success clears them."""

    def __init__(self, free: int, base: float, cap: float, window: float):
        self.free, self.base, self.cap, self.window = free, base, cap, window
        self._d: dict[str, list] = {}  # key -> [failures, last_failure, blocked_until]
        self._lock = threading.Lock()

    def retry_after(self, key: str) -> int:
        """Seconds the key must wait, or 0 if it may try now."""
        now = time.monotonic()
        with self._lock:
            e = self._d.get(key)
            if not e:
                return 0
            if now - e[1] > self.window and now >= e[2]:
                del self._d[key]
                return 0
            return max(0, math.ceil(e[2] - now))

    def fail(self, key: str) -> int:
        """Records a failure; returns the seconds the key is now blocked for (0 if none)."""
        now = time.monotonic()
        with self._lock:
            if len(self._d) > 20000:
                self._prune(now)
            e = self._d.get(key)
            if not e or now - e[1] > self.window:
                e = self._d[key] = [0, now, 0.0]
            e[0] += 1
            e[1] = now
            over = e[0] - self.free + 1
            if over > 0:
                wait = min(self.cap, self.base * 2 ** (over - 1))
                e[2] = now + wait
                return math.ceil(wait)
            return 0

    def success(self, key: str):
        with self._lock:
            self._d.pop(key, None)

    def reset(self):
        with self._lock:
            self._d.clear()

    def _prune(self, now):
        for k in [k for k, e in self._d.items() if now - e[1] > self.window and now >= e[2]]:
            del self._d[k]


# Per address: generous, because a whole hostel or the campus Wi-Fi can share one address.
# After 20 failures: blocked 30 s, then 1 min, 2 min ... up to 15 min per further failure.
ip_limiter = Limiter(free=config.LOGIN_IP_FREE, base=30, cap=900, window=3600)
# Per account, for emails without a password account, so they behave like real accounts (which are
# switched to code-only sign-in in the database after 3 wrong passwords, see auth.password_login):
# after 3 failures the password form is refused for a day.
account_limiter = Limiter(free=config.LOGIN_ACCOUNT_FREE, base=86400, cap=86400, window=86400)


class TooManyAttempts(Exception):
    def __init__(self, retry_after: int, path: str):
        self.retry_after = max(1, int(retry_after))
        self.path = path


def wait_text(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} seconds"
    m = math.ceil(seconds / 60)
    return "1 minute" if m == 1 else f"{m} minutes"
