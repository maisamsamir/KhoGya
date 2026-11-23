---
title: Khogya
emoji: 🔎
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: AI lost & found for the NUST campus
---

# Khogya: AI lost & found for NUST

Students report lost or found items (category, place or route, time window, description, photos).
Khogya filters the found items, scores each candidate on text, photo, place and time, combines
those scores with a Random Forest, and shows the **top 3 matches with a match % and reasons**, or
**"no confident match"**. Found items are never browsable. Owners claim privately with a detail only
they would know, the finder confirms, contacts are shared, and the handover is logged.

## Stack

| Part | Choice |
|---|---|
| Web | FastAPI + Jinja templates + a little vanilla JS (no frontend build) |
| Text AI | Sentence Transformers `all-MiniLM-L6-v2` |
| Photo AI | CLIP `clip-ViT-B-32` (photo-photo and description-photo similarity) |
| Ranker | scikit-learn Random Forest over 11 pair features (`app/ai/features.py`) |
| DB | SQLite locally, Supabase Postgres in production (same code, SQLAlchemy) |
| Photos | Local folder locally, private Supabase Storage bucket in production |
| Sign-in | 6-digit email code, NUST domains only. Emails via Brevo's HTTPS API |
| Hosting | Hugging Face Spaces (Docker, free CPU) |
| Places | `app/data/locations.json`, built from the zoned campus dataset (52 places, 9 zones) |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 7860
```

Open http://localhost:7860. With no `.env`, it uses SQLite, stores photos in `uploads/`, and
shows the sign-in code on screen (dev mode). The first report downloads the AI models (~700 MB).
Set `AI_MODE=light` to skip the models while working on the UI.

Tests: `AI_MODE=light pytest -q` (add `TEST_DATABASE_URL=postgresql://...` to run them on Postgres).

## How matching works

1. **Filters**: same category (or "Other"), found no earlier than 1 h before it was lost and within 30 days,
   and within 900 m. A route like "C3 to SINES" is the straight path between the two buildings, so an
   item found near that path counts as close.
2. **Features** for each remaining pair: text similarity, keyword overlap, photo similarity,
   description-to-photo similarity, distance, same zone, hours between lost and found, size of the lost time window.
3. **Random Forest** turns them into a match probability. Top 3 at or above `MATCH_THRESHOLD` (35%) are shown.
4. When someone reports a found item, every open lost report is re-checked and owners whose top 3 now
   include it get a private notification (in-app + email).

## Evaluation and training

See [eval/README.md](eval/README.md). In short:

```bash
python -m scripts.evaluate --data eval/real          # top-1/top-3 vs keyword-search baseline
python -m scripts.train_ranker --data eval/real --synthetic   # retrain the shipped model
```

The shipped `app/models/ranker.joblib` is trained on simulated pairs only, until real data replaces it.

## Deploy

See [DEPLOY.md](DEPLOY.md).
