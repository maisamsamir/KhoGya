# Khogya evaluation (2026-12-14 07:44)

- Data: `live database`: 7 lost reports, 7 found reports, AI embeddings stored by the app
- Filters keep 6 of 6 true pairs (100%) and cut candidates from 41 to 11 pairs
- Random Forest scores use 5-fold cross-validation grouped by lost report

| Method | Top-1 | Top-3 | MRR | 'No match' correct |
|---|---|---|---|---|
| Keyword search (baseline) | 83% | 100% | 0.92 | n/a |
| Text model only | 100% | 100% | 1.00 | n/a |
| Photo (CLIP) only | 100% | 100% | 1.00 | n/a |
| Khogya: filters + weighted score | 100% | 100% | 1.00 | n/a |
| Khogya: filters + Random Forest | 100% | 100% | 1.00 | n/a |
| Khogya as shown to users (RF, >= 35%) | 100% | 100% | 1.00 | 100% of 1 |

Held-out test: model trained on 70% of the lost reports, scored on the other 2 (30%):

| Method | Top-1 | Top-3 | MRR | 'No match' correct |
|---|---|---|---|---|
| Keyword search (baseline) | 100% | 100% | 1.00 | n/a |
| Khogya: filters + Random Forest | 100% | 100% | 1.00 | n/a |
| Khogya as shown to users (>= 35%) | 100% | 100% | 1.00 | 100% of 1 |

Threshold sweep (RF, as shown to users):

| Threshold | Top-3 | 'No match' correct |
|---|---|---|
| 0.10 | 100% | 100% |
| 0.15 | 100% | 100% |
| 0.20 | 100% | 100% |
| 0.25 | 100% | 100% |
| 0.30 | 100% | 100% |
| 0.35 | 100% | 100% |
| 0.40 | 100% | 100% |
| 0.45 | 100% | 100% |
| 0.50 | 100% | 100% |
| 0.55 | 100% | 100% |
| 0.60 | 67% | 100% |
| 0.65 | 67% | 100% |
| 0.70 | 50% | 100% |
| 0.75 | 50% | 100% |
| 0.80 | 50% | 100% |
| 0.85 | 0% | 100% |
| 0.90 | 0% | 100% |

Place/time weight sweep (CONTEXT_WEIGHT, now 0.2; 0 = place and time ignored). Margin = true match's score minus the best wrong one (bigger is safer):

| Weight | Top-1 | Top-3 | 'No match' correct | Margin avg | Margin worst |
|---|---|---|---|---|---|
| 0.0 | 100% | 100% | 100% | +0.487 | +0.212 |
| 0.1 | 100% | 100% | 100% | +0.488 | +0.207 |
| 0.2 | 100% | 100% | 100% | +0.490 | +0.201 |
| 0.3 | 100% | 100% | 100% | +0.491 | +0.196 |
| 0.5 | 100% | 100% | 100% | +0.493 | +0.185 |

Photo/description lead sweep (LEAD_WEIGHT, now 0.3; 0 = the forest alone). Margin = true match's score minus the best wrong one (bigger is safer):

| Weight | Top-1 | Top-3 | 'No match' correct | Margin avg | Margin worst |
|---|---|---|---|---|---|
| 0.0 | 100% | 100% | 100% | +0.468 | +0.177 |
| 0.1 | 100% | 100% | 100% | +0.475 | +0.185 |
| 0.2 | 100% | 100% | 100% | +0.482 | +0.193 |
| 0.3 | 100% | 100% | 100% | +0.490 | +0.201 |
| 0.5 | 100% | 100% | 100% | +0.504 | +0.218 |
