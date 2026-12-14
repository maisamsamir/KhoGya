# Khogya: AI lost & found for NUST

Students report lost or found items (category, place or route, time window, description, photos).
Khogya filters the found items, scores how alike each candidate is (description and photo) with a
Random Forest, nudges that score by place and time, and shows the **top 3 matches with a match % and reasons**, or
**"no confident match"**. Found items are never browsable. Owners claim privately with a detail only
they would know, the finder confirms, contacts are shared, and the handover is logged.

## Stack

| Part | Choice |
|---|---|
| Web | FastAPI + Jinja templates + a little vanilla JS (no frontend build) |
| Text AI | `all-MiniLM-L6-v2` (int8 ONNX via onnxruntime; Sentence Transformers optional) |
| Photo AI | CLIP ViT-B/32 (int8 ONNX; photo-photo and description-photo similarity) |
| Ranker | scikit-learn Random Forest over 6 description/photo features (place and time as a soft nudge), exported to numpy for a small server |
| DB | SQLite locally, Supabase Postgres in production (same code, SQLAlchemy) |
| Photos | Local folder locally, private Supabase Storage bucket in production |
| Sign-in | 6-digit email code, NUST domains only. Emails via Brevo's HTTPS API |
| Hosting | Render free web service (512 MB), see `render.yaml` |
| Places | `app/data/locations.json`, built from the zoned campus dataset (52 places, 9 zones) |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 7860
```

Open http://localhost:7860. With no `.env`, it uses SQLite, stores photos in `uploads/`, and
shows the sign-in code on screen (dev mode). The first start downloads the AI models (~180 MB).
Set `AI_MODE=light` to skip the models while working on the UI.

Tests: `AI_MODE=light pytest -q` (add `TEST_DATABASE_URL=postgresql://...` to run them on Postgres).

## How matching works

1. **Filters**: same category (or "Other"), found no earlier than 24 h before it was lost and within 30 days.
   There's no distance cut-off by default (items get moved, owners misremember); set `MAX_PLACE_DISTANCE_M` to add one.
2. **How alike are they?** A Random Forest looks at text similarity, keyword overlap, photo similarity and
   description-to-photo similarity, and gives a probability that it's the same item. More similar never scores lower.
   That probability is then led by the strongest evidence (`LEAD_WEIGHT`, 30%): when both reports have a photo,
   by how alike the photos look; when either has none, by how alike the descriptions are, and more strongly
   (`LEAD_WEIGHT_NO_PHOTO`, 60%), so an owner who has no photo of what they lost isn't punished for it.
3. **Do place and time fit?** Distance on campus and the hours in between can lower that probability by at most
   `PLACE_WEIGHT` (50%) and `TIME_WEIGHT` (15%). A few steps away costs little (90 m: about 13%), but about 300 m
   on campus is a different place (310 m: about 40%). They can't lift a weak match.
   A route like "C3 to SINES" is the straight path between the two buildings.
   Time counts one way: being found after the loss is normal (half credit only after 3 days), but a found report
   whose time ends before the loss started is suspicious. After 1 h of slack for clock mistakes it is cut by up to
   `EARLY_WEIGHT` (60%), half of that after 6 h; more than 24 h before, it's dropped.
4. Top 3 at or above `MATCH_THRESHOLD` (35%) are shown.
5. When someone reports a found item, every open lost report is re-checked and owners whose top 3 now
   include it get a private notification (in-app + email).

## Evaluation and training

See [eval/README.md](eval/README.md). In short:

```bash
python -m scripts.evaluate --data eval/real          # top-1/top-3 vs keyword-search baseline
python -m scripts.train_ranker --data eval/real --synthetic   # retrain the shipped model
```

The shipped `app/models/ranker.npz` is trained on simulated pairs only, until real data replaces it.

## Deploy

See [DEPLOY.md](DEPLOY.md).
