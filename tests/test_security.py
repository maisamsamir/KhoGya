import re

from fastapi.testclient import TestClient

from app import security
from app.main import app
from tests.test_flow import PASSWORD, login


def _csrf(c, path="/login"):
    return re.search(r'name="csrf" value="([^"]+)"', c.get(path).text).group(1)


def test_security_headers_on_pages_and_static():
    with TestClient(app, follow_redirects=False) as c:
        for path in ["/", "/login", "/static/style.css", "/healthz"]:
            h = c.get(path).headers
            assert h["x-frame-options"] == "DENY"
            assert "frame-ancestors 'none'" in h["content-security-policy"]
            assert "script-src 'self'" in h["content-security-policy"]
            assert h["x-content-type-options"] == "nosniff"
            assert h["referrer-policy"] and h["permissions-policy"]
        # HSTS only over https
        assert "strict-transport-security" not in c.get("/").headers
    with TestClient(app, base_url="https://testserver") as c:
        assert "max-age=" in c.get("/").headers["strict-transport-security"]


def test_no_inline_scripts_in_templates():
    import pathlib
    for f in pathlib.Path("app/templates").rglob("*.html"):
        t = f.read_text()
        assert not re.search(r"<script(?![^>]*\bsrc=)", t), f"inline <script> in {f}"
        assert not re.search(r"\son[a-z]+=", t), f"inline event handler in {f}"
        assert "<style" not in t, f"inline <style> in {f}"


def test_unknown_account_is_throttled_like_a_real_one():
    with TestClient(app, follow_redirects=False) as c:
        codes = []
        for _ in range(5):
            codes.append(c.post("/login", data={"csrf": _csrf(c), "email": "nobody.here@nust.edu.pk",
                                                "password": "guess-123"}).status_code)
        assert codes == [303, 303, 429, 429, 429]  # same as a real account: code sign-in only


def test_password_guessing_from_one_address_backs_off():
    with TestClient(app, follow_redirects=False) as c:
        statuses = []
        for i in range(security.ip_limiter.free + 2):
            statuses.append(c.post("/login", data={"csrf": _csrf(c), "email": f"user{i}@nust.edu.pk",
                                                   "password": "guess-123"}).status_code)
        assert statuses[-1] == 429
        # requests without the form token are limited too
        assert c.post("/login", data={"email": "a@nust.edu.pk", "password": "x"}).status_code == 429


def test_missing_csrf_counts_as_a_failure():
    with TestClient(app, follow_redirects=False) as c:
        for _ in range(security.ip_limiter.free):
            assert c.post("/login", data={"email": "a@nust.edu.pk", "password": "x"}).status_code == 400
        assert c.post("/login", data={"email": "a@nust.edu.pk", "password": "x"}).status_code == 429


def test_client_ip_ignores_spoofed_forwarded_for():
    with TestClient(app, follow_redirects=False) as c:
        for i in range(security.ip_limiter.free + 1):
            c.post("/login", data={"email": "a@nust.edu.pk", "password": "x"},
                   headers={"X-Forwarded-For": f"10.0.0.{i}"})
        r = c.post("/login", data={"email": "a@nust.edu.pk", "password": "x"}, headers={"X-Forwarded-For": "10.9.9.9"})
        assert r.status_code == 429
        # a different real visitor (as Cloudflare reports it) is not affected
        r = c.post("/login", data={"csrf": _csrf(c), "email": "b@nust.edu.pk", "password": "x"},
                   headers={"CF-Connecting-IP": "203.0.113.7"})
        assert r.status_code == 303


def test_block_expires_and_success_clears_account():
    lim = security.Limiter(free=3, base=0.05, cap=0.05, window=60)
    assert lim.fail("k") == 0 and lim.fail("k") == 0 and lim.fail("k") > 0
    assert lim.retry_after("k") > 0
    import time; time.sleep(0.06)
    assert lim.retry_after("k") == 0
    lim.success("k")
    assert lim.fail("k") == 0


def test_right_password_still_works_after_a_few_mistakes():
    with TestClient(app, follow_redirects=False) as c:
        login(c, "few.mistakes@nust.edu.pk")
    with TestClient(app, follow_redirects=False) as c:
        for _ in range(2):
            c.post("/login", data={"csrf": _csrf(c), "email": "few.mistakes@nust.edu.pk", "password": "wrong-pass-1"})
        r = c.post("/login", data={"csrf": _csrf(c), "email": "few.mistakes@nust.edu.pk", "password": PASSWORD})
        assert r.status_code == 303 and not r.headers["location"].startswith("/login")
