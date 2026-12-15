"""All settings come from environment variables so the same code runs locally and on Render."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent


def _load_dotenv(path: Path):
    """Read KEY=VALUE lines from .env (if present). Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value[:1] in "\"'" and value[:1] and value.count(value[0]) >= 2:
            value = value[1:value.index(value[0], 1)]
        else:
            value = value.split(" #", 1)[0].strip()
        os.environ.setdefault(key.strip(), value)


if not os.getenv("KHOGYA_NO_DOTENV"):
    _load_dotenv(ROOT_DIR / ".env")


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# Database: SQLite locally, Supabase Postgres in production
# (use the Supabase "Session pooler" connection string, postgresql://...)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT_DIR / 'khogya.db'}")
for _p in ("postgres://", "postgresql://"):
    if DATABASE_URL.startswith(_p):
        DATABASE_URL = "postgresql+psycopg://" + DATABASE_URL[len(_p):]

SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
SITE_URL = os.getenv("SITE_URL", "http://localhost:7860").rstrip("/")
# A public site must not run on the built-in development key (anyone could forge sign-in cookies)
if SITE_URL.startswith("https") and SECRET_KEY in {"dev-secret-change-me", "local-dev-only", "change-me-to-a-long-random-string"}:
    raise RuntimeError("Set SECRET_KEY to a long random value before serving the site publicly.")
# Secure cookies when served over https
COOKIE_SECURE = _bool("COOKIE_SECURE", SITE_URL.startswith("https"))
# Where the visitor's real address comes from behind the host's proxy (first one present wins).
# Render puts Cloudflare in front, which sets these itself; X-Forwarded-For can be faked.
CLIENT_IP_HEADERS = [h.strip().lower() for h in os.getenv("CLIENT_IP_HEADERS", "cf-connecting-ip,true-client-ip").split(",") if h.strip()]
# Sign-in brute-force protection: failures allowed before slowing down (see app/security.py)
LOGIN_IP_FREE = int(os.getenv("LOGIN_IP_FREE", "20"))
LOGIN_ACCOUNT_FREE = int(os.getenv("LOGIN_ACCOUNT_FREE", "3"))

# Sign-in: only these email domains (and their subdomains) may sign in
ALLOWED_EMAIL_DOMAINS = [
    d.strip().lower().lstrip("@")
    for d in os.getenv("ALLOWED_EMAIL_DOMAINS", "nust.edu.pk,seecs.edu.pk").split(",")
    if d.strip()
]
OTP_TTL_MINUTES = int(os.getenv("OTP_TTL_MINUTES", "10"))

# Email: "console" (prints the code, dev only), "brevo" (HTTPS API, works where SMTP is blocked), or "smtp"
EMAIL_BACKEND = os.getenv("EMAIL_BACKEND", "console")
EMAIL_FROM = os.getenv("EMAIL_FROM", "khogya@example.com")
EMAIL_FROM_NAME = os.getenv("EMAIL_FROM_NAME", "KhoGya")
BREVO_API_KEY = os.getenv("BREVO_API_KEY", "")
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
# Show the sign-in code on the page (only for local dev / demos, never in production)
SHOW_DEV_CODE = _bool("SHOW_DEV_CODE", EMAIL_BACKEND == "console")

# Photo storage: "local" (folder on disk) or "supabase" (Supabase Storage bucket)
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local")
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(ROOT_DIR / "uploads")))
SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "khogya-photos")
MAX_PHOTOS = 3
MAX_PHOTO_BYTES = 8 * 1024 * 1024

# AI
# "onnx" = MiniLM + CLIP as small ONNX files (default, fits 512 MB)
# "full" = same models through Sentence Transformers/PyTorch (needs ~2 GB RAM)
# "light" = hashing only, no models (tests)
AI_MODE = os.getenv("AI_MODE", "onnx")
TEXT_MODEL = os.getenv("TEXT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "sentence-transformers/clip-ViT-B-32")
RANKER_PATH = Path(os.getenv("RANKER_PATH", str(BASE_DIR / "models" / "ranker.npz")))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.35"))  # below this: "no confident match"
# How much place and time can lower a match score. The description and photo decide the score; a far place can
# lower it by up to PLACE_WEIGHT (50%) and a late find by up to TIME_WEIGHT (15%). Neither can lift a poor match.
# On campus ~300 m is already a different place: place fit = 1 / (1 + (distance / PLACE_SCALE_M)^2), so a few
# steps cost little (90 m: about 13%) but 310 m costs about 40% and 600 m about 47%.
PLACE_WEIGHT = float(os.getenv("PLACE_WEIGHT", os.getenv("CONTEXT_WEIGHT", "0.5")))
PLACE_SCALE_M = float(os.getenv("PLACE_SCALE_M", "150"))
PLACE_UNKNOWN_FIT = float(os.getenv("PLACE_UNKNOWN_FIT", "0.7"))  # a report without a place: a small cut
TIME_WEIGHT = float(os.getenv("TIME_WEIGHT", "0.15"))
CONTEXT_WEIGHT = PLACE_WEIGHT  # older name, used by the evaluation's weight sweep
# Lean on the strongest evidence: when both reports have photos, blend this share of the score from how alike the
# photos look; when either has none, blend it from how alike the descriptions are. 0 = the forest alone.
LEAD_WEIGHT = float(os.getenv("LEAD_WEIGHT", "0.3"))
# Without a photo pair (usually the owner has no photo of what they lost) the forest can't get past ~0.7, so the
# description leads more: this share of the score comes from the bars, and a photo-fit bar counts half.
LEAD_WEIGHT_NO_PHOTO = float(os.getenv("LEAD_WEIGHT_NO_PHOTO", "0.6"))
# Colour check (app/ai/colour.py): score x (1 - COLOUR_WEIGHT x (1 - colour fit)). Clearly different colours
# (fit 0) lose COLOUR_WEIGHT; similar ones (fit COLOUR_CLOSE_FIT) lose a little. A photo's colour is used only
# when CLIP's top colour gets at least COLOUR_PHOTO_SURE.
COLOUR_WEIGHT = float(os.getenv("COLOUR_WEIGHT", "0.5"))
COLOUR_CLOSE_FIT = float(os.getenv("COLOUR_CLOSE_FIT", "0.75"))
COLOUR_PHOTO_SURE = float(os.getenv("COLOUR_PHOTO_SURE", "0.4"))
# Time counts one way. A found report filed after the loss is normal (mild penalty); one whose time ends before the
# loss started is suspicious: after EARLY_GRACE_H hours of slack for clock mistakes, the score is cut by up to
# EARLY_WEIGHT, half of that after EARLY_HALF_H hours. Further than EARLY_SLACK_H hours before, it's dropped.
EARLY_GRACE_H = float(os.getenv("EARLY_GRACE_H", "1"))
EARLY_HALF_H = float(os.getenv("EARLY_HALF_H", "6"))
EARLY_WEIGHT = float(os.getenv("EARLY_WEIGHT", "0.6"))
EARLY_SLACK_H = float(os.getenv("EARLY_SLACK_H", "24"))
TOP_K = 3

# Filters
# 0 = no distance cut-off: items get moved (to a desk, a guard) and owners misremember, so distance is only
# a soft clue (see PLACE_WEIGHT). Set e.g. 1500 to drop items found far across campus.
MAX_PLACE_DISTANCE_M = float(os.getenv("MAX_PLACE_DISTANCE_M", "0"))
MAX_DAYS_BETWEEN = int(os.getenv("MAX_DAYS_BETWEEN", "30"))
MAX_LOST_REPORTS_PER_DAY = int(os.getenv("MAX_LOST_REPORTS_PER_DAY", "5"))

ADMIN_EMAILS = [e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()]
# Shown on the Help page and sent a copy of every support request. Defaults to the first admin.
SUPPORT_EMAIL = os.getenv("SUPPORT_EMAIL", "").strip() or (ADMIN_EMAILS[0] if ADMIN_EMAILS else "")
# The public contact address shown in the footer and on the Help page: KhoGya's own mailbox, not a person's.
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "").strip() or "khogya.nust@gmail.com"
SUPPORT_TOPICS = ["Can't sign in / no code email", "Problem with a report", "Problem with a match or claim",
                  "False claim or misuse", "Bug or something not working", "Other"]

SCHOOLS = [
    "SEECS", "SMME", "SCME", "SCEE / NICE", "SINES", "SNS", "S3H", "NBS", "SADA", "ASAB", "NSHS",
    "IESE", "CIPS", "NLS", "IAEC", "RIMMS", "NCAI", "Staff / Faculty", "Other",
]

BATCHES = [str(y) for y in range(2026, 2014, -1)]

CATEGORIES = [
    "Phone", "Wallet / Purse", "ID / Cards", "Keys", "Bag / Backpack", "Laptop / Tablet",
    "Earbuds / Headphones", "Charger / Cable", "Water bottle", "Glasses", "Watch / Jewellery",
    "Clothing", "Umbrella", "Books / Notes", "Stationery / Calculator", "Other",
]
