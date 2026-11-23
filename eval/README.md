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

## 2. Put it in a folder
```
eval/real/
  reports.csv
  photos/        (the image files named in reports.csv)
```
`reports.csv` columns (see `eval/sample/reports.csv`):

| column | example | notes |
|---|---|---|
| id | L1 / F1 | any unique id |
| kind | lost / found | |
| object_id | o7 | same value on the lost and found report of the same physical object |
| category | Water bottle | one of the app's categories |
| title | blue Milton bottle | |
| description | steel, NUST sticker | |
| place | `C3` or `C3 to SINES` | names or aliases from the location dataset |
| time_from / time_to | 2026-11-10T09:00 | |
| photos | `o7_a.jpg;o7_b.jpg` | optional for lost, needed for found |

## 3. Run
```bash
python -m scripts.evaluate --data eval/real
```
It prints and saves `eval/real/results.md` with top-1, top-3, MRR and "no match" correctness for:
keyword search (baseline), text model only, photo only, Khogya with a weighted score, and Khogya with the
Random Forest (5-fold cross-validation grouped by lost report, so no item is scored by a model that
was trained on it). It also sweeps the "no confident match" threshold.

## 4. Ship the trained model
```bash
python -m scripts.train_ranker --data eval/real --synthetic
```
Then set `MATCH_THRESHOLD` to the value the sweep suggests and redeploy.

`eval/sample/` is a small made-up, text-only set to check the scripts work. Its numbers mean nothing.
