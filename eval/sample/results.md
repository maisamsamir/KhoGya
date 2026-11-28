# Khogya evaluation (2026-11-28 16:38)

- Data: `eval/sample`: 22 lost reports, 25 found reports, AI mode `light`
- Filters keep 19 of 19 true pairs (100%) and cut candidates from 550 to 36 pairs
- Random Forest scores use 5-fold cross-validation grouped by lost report

| Method | Top-1 | Top-3 | MRR | 'No match' correct |
|---|---|---|---|---|
| Keyword search (baseline) | 53% | 100% | 0.76 | n/a |
| Text model only | 68% | 100% | 0.84 | n/a |
| Khogya: filters + weighted score | 74% | 100% | 0.87 | n/a |
| Khogya: filters + Random Forest | 100% | 100% | 1.00 | n/a |
| Khogya as shown to users (RF, >= 35%) | 100% | 100% | 1.00 | 100% of 3 |

Held-out test: model trained on 70% of the lost reports, scored on the other 7 (30%):

| Method | Top-1 | Top-3 | MRR | 'No match' correct |
|---|---|---|---|---|
| Keyword search (baseline) | 50% | 100% | 0.75 | n/a |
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
| 0.40 | 95% | 100% |
| 0.45 | 95% | 100% |
| 0.50 | 95% | 100% |
| 0.55 | 89% | 100% |
| 0.60 | 89% | 100% |
| 0.65 | 89% | 100% |
| 0.70 | 89% | 100% |
| 0.75 | 79% | 100% |
| 0.80 | 58% | 100% |
| 0.85 | 21% | 100% |
| 0.90 | 0% | 100% |
