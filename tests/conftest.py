import os, sys, tempfile
_tmp = tempfile.mkdtemp()
os.environ.update(KHOGYA_NO_DOTENV="1", AI_MODE="light", DATABASE_URL=os.getenv("TEST_DATABASE_URL", f"sqlite:///{_tmp}/t.db"), UPLOAD_DIR=f"{_tmp}/up",
                  EMAIL_BACKEND="console", RANKER_PATH=f"{_tmp}/none.npz", ADMIN_EMAILS="admin@nust.edu.pk")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest


@pytest.fixture(autouse=True)
def _fresh_login_limits():
    """Every test starts with clean sign-in attempt counters (all tests share one client address)."""
    from app import security
    security.ip_limiter.reset()
    security.account_limiter.reset()
    yield
