# Deploying Khogya (all free tiers)

## 1. Supabase (database + photo storage)
1. Create a project at https://supabase.com (region: closest to Pakistan, e.g. Mumbai `ap-south-1`).
2. **Database URL**: Project Settings → Database → Connection string → **Session pooler** (port 5432).
   Replace `[YOUR-PASSWORD]`. This is `DATABASE_URL`. (HF Spaces has no IPv6, so use the pooler, not the direct host.)
3. **API**: Project Settings → API → copy the Project URL (`SUPABASE_URL`) and the `service_role` key (`SUPABASE_SERVICE_KEY`).
4. Nothing else: the app creates its tables and the private `khogya-photos` bucket on first start.
   Note: free projects pause after 7 days without traffic; open the dashboard to resume.

## 2. Brevo (sign-in emails)
Hugging Face blocks SMTP ports, so emails go out over Brevo's HTTPS API (free, 300/day).
1. Sign up at https://www.brevo.com, then Senders, Domains & Dedicated IPs → add and verify a sender email.
2. SMTP & API → API keys → create a key → `BREVO_API_KEY`. Set `EMAIL_FROM` to the verified sender.

## 3. Hugging Face Space
1. https://huggingface.co/new-space → name `khogya`, SDK **Docker**, hardware **CPU basic (free)**.
2. Settings → Variables and secrets. Add as **secrets**: `SECRET_KEY` (any long random string),
   `DATABASE_URL`, `SUPABASE_SERVICE_KEY`, `BREVO_API_KEY`. Add as **variables**: `SITE_URL`
   (`https://<user>-khogya.hf.space`), `STORAGE_BACKEND=supabase`, `SUPABASE_URL`, `EMAIL_BACKEND=brevo`,
   `EMAIL_FROM`, `ALLOWED_EMAIL_DOMAINS`, `ADMIN_EMAILS`.
3. Push the code:
   ```bash
   git remote add space https://huggingface.co/spaces/<user>/khogya
   git push space main        # use a write token as the password
   ```
   The first build takes ~10 minutes (it bakes the AI models into the image).
4. Open `https://<user>-khogya.hf.space` directly (not the huggingface.co page) so sign-in cookies work on phones.

Free Spaces sleep after 48 h without visitors and wake on the next visit (~1 min).

## Optional: deploy from GitHub automatically
Add a GitHub Action that pushes `main` to the Space on every commit (`HF_TOKEN` as a repo secret).
`.github/workflows/deploy-space.yml` is included for this.
