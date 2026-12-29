# Extra check on the main test, added after the scores were seen

Made by `src/sensitivity.py`. All three seeds together, not corrected for the number of tests. The three seeds count as fixed.

| Comparison | Difference | 95% by product | p | 95% by verb | p |
|---|---|---|---|---|---|
| 2b-B minus 2b-A | +0.31 | -0.32 to +0.77 | 0.3463 | -0.23 to +0.92 | 0.3365 |
| 0.8b-B minus 0.8b-A | +2.88 | +1.98 to +3.94 | 0.0001 | +1.99 to +3.95 | 0.0001 |
| 2b-A minus 2b-lora | -1.35 | -1.83 to -0.87 | 0.0001 | -2.09 to -0.72 | 0.0001 |
| 0.8b-A minus 0.8b-lora | +0.85 | -0.58 to +2.18 | 0.2663 | +0.03 to +1.68 | 0.0588 |
| 270m-A minus 270m-lora | +2.81 | +0.29 to +5.75 | 0.0469 | +1.52 to +4.04 | 0.0001 |
| 2b-D minus 2b-C | +1.33 | +0.64 to +2.03 | 0.0002 | +0.42 to +2.14 | 0.0046 |
| 0.8b-D minus 0.8b-C | +1.37 | +0.71 to +2.04 | 0.0001 | +0.43 to +2.17 | 0.0055 |
| 270m-D minus 270m-C | +1.44 | +0.15 to +2.63 | 0.0210 | +0.59 to +2.33 | 0.0014 |
| 2b-A minus teacher-9b-lora-lr2e-5 | -2.56 | -3.25 to -1.84 | 0.0001 | -4.10 to -1.24 | 0.0001 |
| 0.8b-A minus teacher-9b-lora-lr2e-5 | -6.49 | -8.18 to -5.03 | 0.0001 | -8.92 to -3.72 | 0.0001 |
| 270m-A minus teacher-9b-lora-lr2e-5 | -15.44 | -18.76 to -12.54 | 0.0001 | -17.23 to -13.72 | 0.0001 |
| 2b-B minus teacher-9b-lora-lr2e-5 | -2.25 | -2.92 to -1.56 | 0.0001 | -3.94 to -0.74 | 0.0005 |
| 0.8b-B minus teacher-9b-lora-lr2e-5 | -3.61 | -5.02 to -2.46 | 0.0001 | -5.45 to -1.15 | 0.0002 |
