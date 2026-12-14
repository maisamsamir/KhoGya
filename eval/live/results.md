# Khogya evaluation (2026-12-14 07:14)

- Data: `live database`: 8 lost reports, 8 found reports, AI embeddings stored by the app
- Filters keep 7 of 7 true pairs (100%) and cut candidates from 56 to 17 pairs
- Random Forest scores use 5-fold cross-validation grouped by lost report

| Method | Top-1 | Top-3 | MRR | 'No match' correct |
|---|---|---|---|---|
| Keyword search (baseline) | 57% | 100% | 0.76 | n/a |
| Text model only | 86% | 100% | 0.90 | n/a |
| Photo (CLIP) only | 100% | 100% | 1.00 | n/a |
| Khogya: filters + weighted score | 100% | 100% | 1.00 | n/a |
| Khogya: filters + Random Forest | 100% | 100% | 1.00 | n/a |
| Khogya as shown to users (RF, >= 35%) | 100% | 100% | 1.00 | 100% of 1 |

Held-out test: model trained on 70% of the lost reports, scored on the other 2 (30%):

| Method | Top-1 | Top-3 | MRR | 'No match' correct |
|---|---|---|---|---|
| Keyword search (baseline) | 0% | 100% | 0.50 | n/a |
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
| 0.60 | 71% | 100% |
| 0.65 | 71% | 100% |
| 0.70 | 57% | 100% |
| 0.75 | 57% | 100% |
| 0.80 | 57% | 100% |
| 0.85 | 14% | 100% |
| 0.90 | 0% | 100% |

Place/time weight sweep (CONTEXT_WEIGHT, now 0.2; 0 = place and time ignored). Margin = true match's score minus the best wrong one (bigger is safer):

| Weight | Top-1 | Top-3 | 'No match' correct | Margin avg | Margin worst |
|---|---|---|---|---|---|
| 0.0 | 86% | 100% | 100% | +0.385 | -0.029 |
| 0.1 | 86% | 100% | 100% | +0.390 | -0.009 |
| 0.2 | 100% | 100% | 100% | +0.395 | +0.011 |
| 0.3 | 100% | 100% | 100% | +0.397 | +0.011 |
| 0.5 | 100% | 100% | 100% | +0.400 | +0.011 |

Photo/description lead sweep (LEAD_WEIGHT, now 0.2; 0 = the forest alone). Margin = true match's score minus the best wrong one (bigger is safer):

| Weight | Top-1 | Top-3 | 'No match' correct | Margin avg | Margin worst |
|---|---|---|---|---|---|
| 0.0 | 100% | 100% | 100% | +0.394 | +0.007 |
| 0.1 | 100% | 100% | 100% | +0.395 | +0.009 |
| 0.2 | 100% | 100% | 100% | +0.395 | +0.011 |
| 0.3 | 100% | 100% | 100% | +0.394 | +0.007 |
| 0.5 | 86% | 100% | 100% | +0.393 | -0.003 |
