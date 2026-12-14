# Deploying Khogya (all free, no card)

Hugging Face now charges for Docker/Gradio Spaces, so Khogya runs on **Render's free web
service** (512 MB RAM). The AI uses the same MiniLM and CLIP models as compressed ONNX files,
which fit in that memory. Database and photos live on Supabase, emails go through Brevo.

## 1. Supabase (database + photo storage)
1. Create a project at https://supabase.com (region: Mumbai `ap-south-1` or Singapore).
2. **Database URL**: click **Connect** at the top → Connection string → **Session pooler**.
   Copy it and replace `[YOUR-PASSWORD]` with your database password. This is `DATABASE_URL`.
3. **API**: Project Settings → API (or API Keys) → copy the Project URL (`SUPABASE_URL`) and the
   `service_role` secret key (`SUPABASE_SERVICE_KEY`). Never share the service key publicly.
4. That's all. The app creates its tables and a private `khogya-photos` bucket on first start.
   Free projects pause after 7 days with no traffic; open the dashboard to resume.

## 2. Brevo (sign-in emails)
1. Sign up at https://www.brevo.com.
2. Senders, Domains & Dedicated IPs → Senders → add and verify your email (e.g. a Gmail). This is `EMAIL_FROM`.
3. SMTP & API → API Keys → Generate a new API key. This is `BREVO_API_KEY`.

## 3. Render (the app)
1. Sign up at https://render.com with your GitHub account (no card needed).
2. New → **Blueprint** → pick the `KhoGya` repo. Render reads `render.yaml` and asks for:
   - `SITE_URL`: `https://khogya.onrender.com` (or whatever URL Render gives the service; you can fix it after the first deploy)
   - `DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` from Supabase
   - `BREVO_API_KEY`, `EMAIL_FROM` from Brevo
   - `ADMIN_EMAILS`: your NUST email(s), comma-separated (gives access to /admin)
   - `SUPPORT_EMAIL` (optional): where support requests are emailed. Defaults to the first admin email.
   - `CONTACT_EMAIL` (optional): the public KhoGya address shown in the footer and on the Help page. Defaults to khogya.nust@gmail.com.
3. Click Apply. The first build takes ~5 minutes (it downloads the AI models once).
4. Every push to `main` on GitHub redeploys automatically.

Free services sleep after 15 minutes without visitors; the next visit wakes them in about a minute.
Before a demo, open the site a couple of minutes early.

### If the Blueprint asks for a card
Create the service by hand instead (free, no card): New → **Web Service** → pick the repo, then:
- Language: **Python 3**, Branch: `main`, Region: Singapore, Root Directory: leave empty
- Build Command: `pip install -r requirements.txt && python -m scripts.download_models`
- Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips '*'`
- Instance Type: **Free**
- Environment Variables: the ones in step 2 above, plus these fixed ones:
  `PYTHON_VERSION=3.13.5`, `HF_HOME=/opt/render/project/src/.hf-cache`, `AI_MODE=onnx`,
  `STORAGE_BACKEND=supabase`, `EMAIL_BACKEND=brevo`, `EMAIL_FROM_NAME=Khogya`,
  `ALLOWED_EMAIL_DOMAINS=nust.edu.pk,seecs.edu.pk`, and `SECRET_KEY` (click **Generate**)
- Advanced → Health Check Path: `/healthz`

## Other hosts
The `Dockerfile` runs the same app on any container host (Google Cloud Run, Koyeb, a VPS).
Set the same environment variables; see `.env.example`.

## Security hardening

- Every response carries a Content-Security-Policy (only this site's own files; no inline
  scripts), `X-Frame-Options: DENY` plus `frame-ancestors 'none'`, `nosniff`, Referrer-Policy,
  Permissions-Policy and, over https, HSTS. See `app/security.py`. Keep scripts in
  `app/static/*.js` files: an inline `<script>` or `onclick=` will be blocked by the browser.
- Sign-in brute-force protection: after 3 wrong passwords in a row for one email (whether or not
  the account exists) the password stops working and the person is sent to "Sign in with a code"
  (HTTP 429). Signing in with the emailed code makes the password work again. After 20 failed
  sign-in attempts from one address, that address is blocked for 30 s, doubling to 15 minutes
  (HTTP 429 with `Retry-After`). The per-account count is kept in the database; the per-address
  one is in memory and resets on restart.
- The visitor's address is read from `CF-Connecting-IP` / `True-Client-IP` (set by Cloudflare in
  front of Render), not from `X-Forwarded-For`, which visitors can fake. Override with
  `CLIENT_IP_HEADERS`; tune with `LOGIN_IP_FREE` and `LOGIN_ACCOUNT_FREE`.
