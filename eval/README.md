# Evaluating Khogya

Goal: 40–60 real objects including look-alikes, measure top-3 accuracy, and compare with a
keyword-search baseline.

## 1. Collect the data
For each object, make **two reports written by different people**, the way real users would:
- a **lost** report by the owner (from memory: rough place or route, time window, description, maybe a photo)
- a **found** report by a teammate who "finds" it (place where it's left, time, their own description, 1–3 photos)

Include **look-alikes**: e.g. 3 black Casio calculators, several blue bottles, a few black phones,
white earbuds cases. Add some found items no one lost (distractors) and a few lost items no one
found (to test "no confident match").

## 2. Fill in the template
Use **`eval/khogya-eval-template.xlsx`** (regenerate with `python -m scripts.make_template`).
It has an Instructions tab, 60 objects pre-numbered (o01–o60) with a lost row and a found row each,
dropdowns for kind, category and place (the app's exact lists), date-time cells, and the photo
file name already filled in for found rows (`o07_found.jpg`). Leave rows you don't need empty.

Then put it in a folder:
```
eval/real/
  reports.xlsx   (the filled-in template)
  photos/        (o01_found.jpg, o01_lost.jpg, ...; JPG or PNG)
```
and check it:
```bash
python -m scripts.check_data --data eval/real
```
It lists any problem row by row (unknown place, missing photo, found before lost, same person wrote
both rows...). A `reports.csv` with the same columns still works too (see `eval/sample/reports.csv`).

## 3. Run
```bash
python -m scripts.evaluate --data eval/real
```
It prints and saves `eval/real/results.md` with top-1, top-3, MRR and "no match" correctness for:
keyword search (baseline), text model only, photo only, Khogya with a weighted score, and Khogya with the
Random Forest. The Random Forest is scored two ways so results aren't overstated: 5-fold
cross-validation grouped by lost report, and a 70/30 held-out split (trained on 70% of the lost
reports, scored on the other 30%). No item is ever scored by a model that was trained on it.
It also sweeps the "no confident match" threshold.

## 4. Ship the trained model
```bash
python -m scripts.train_ranker --data eval/real --synthetic
```
Then set `MATCH_THRESHOLD` to the value the sweep suggests and redeploy.

The results also include a **place/time weight sweep**: top-3 accuracy when place and time count 0%, 10%,
20%, 30% or 50%. If a different weight clearly wins on your data, set `CONTEXT_WEIGHT` to it (an environment
variable on Render, no code change).

It also sweeps **`LEAD_WEIGHT`**, how much the photo (both reports have one) or the description (otherwise) leads
the score. Both sweeps show a **margin**: the true match's score minus the best wrong candidate's. When every
setting gets the same top-3, pick the one with the bigger margin (it's safer with more look-alikes).

## Using the live app's reports instead
Reports the team entered in the deployed app can be evaluated and trained on directly, using the embeddings the app
already stored (no AI models or photos needed). With `DATABASE_URL` pointing at Supabase (e.g. in your `.env`):
```bash
python -m scripts.evaluate --db --labels eval/live/labels.csv --with-synthetic
python -m scripts.train_ranker --db --labels eval/live/labels.csv --synthetic
```
Which lost and found reports are the same object comes from handovers both sides confirmed, plus
`eval/live/labels.csv` (`lost_id,found_id` by report number; `found_id` = `skip` leaves a lost report out, e.g. a
duplicate; `lost_id` = `skip` leaves a found report out). Results go to `eval/live/results.md`.

`eval/sample/` is a small made-up, text-only set to check the scripts work. Its numbers mean nothing.
