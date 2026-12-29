# Five more seeds: 0.8B, labels plus five teachers (B) against labels only (A)

Made by `src/more_seeds.py`. Rules fixed before these runs were trained. Differences in points. Seeds 42 to 44 were seen before.

## New products (`test`)

| Seed | A | B | B minus A | A: add read as remove | B: add read as remove |
|---|---|---|---|---|---|
| 42 | 89.12 | 93.44 | +4.31 | 218 | 60 |
| 43 | 92.62 | 92.88 | +0.25 | 6 | 107 |
| 44 | 88.58 | 92.67 | +4.08 | 290 | 101 |
| 45 | 92.21 | 91.08 | -1.12 | 71 | 199 |
| 46 | 88.92 | 92.31 | +3.40 | 268 | 133 |
| 47 | 89.06 | 92.54 | +3.48 | 243 | 138 |
| 48 | 92.25 | 93.46 | +1.21 | 147 | 59 |
| 49 | 92.60 | 93.33 | +0.73 | 10 | 67 |

| Tier | Five new seeds | 95% over seeds | All eight seeds | 95% over seeds |
|---|---|---|---|---|
| All | +1.54 | -0.87 to +3.95 | +2.04 | +0.34 to +3.74 |
| tier_0_clean | +1.22 | -0.84 to +3.27 | +1.69 | -0.07 to +3.44 |
| tier_1_lexical | +1.47 | -1.69 to +4.63 | +2.14 | +0.10 to +4.17 |
| tier_2_conversational | +2.05 | -0.89 to +4.99 | +2.62 | +0.53 to +4.72 |
| tier_3_cognitive | +1.42 | -1.38 to +4.22 | +1.72 | +0.02 to +3.42 |

**Confirmed by the new seeds: no** (the whole interval of the five new seeds above zero)

Five new seeds, 95% interval by product: +0.89 to +2.27

Five new seeds, 95% interval by verb: +0.91 to +2.23

## Familiar products (`val_b`)

| Seed | A | B | B minus A |
|---|---|---|---|
| 42 | 99.33 | 99.08 | -0.25 |
| 43 | 99.54 | 99.20 | -0.34 |
| 44 | 99.33 | 99.08 | -0.25 |
| 45 | 99.62 | 99.24 | -0.38 |
| 46 | 99.54 | 99.16 | -0.38 |
| 47 | 99.54 | 99.12 | -0.42 |
| 48 | 99.50 | 99.24 | -0.25 |
| 49 | 99.37 | 99.12 | -0.25 |

| Tier | Five new seeds | 95% over seeds | All eight seeds | 95% over seeds |
|---|---|---|---|---|
| All | -0.34 | -0.43 to -0.24 | -0.31 | -0.37 to -0.26 |
| tier_0_clean | +0.00 | +0.00 to +0.00 | +0.00 | +0.00 to +0.00 |
| tier_1_lexical | -1.34 | -1.73 to -0.95 | -1.26 | -1.50 to -1.02 |
| tier_2_conversational | +0.00 | +0.00 to +0.00 | +0.00 | +0.00 to +0.00 |
| tier_3_cognitive | +0.00 | +0.00 to +0.00 | +0.00 | +0.00 to +0.00 |
