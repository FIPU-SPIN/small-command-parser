# Products that are not on the list

Made by `src/missing_products.py` from saved answers. Rules fixed before scoring (`docs/rules.md`). The program reports a product as missing if **larger** is below **0.88**, chosen on tuning data. Numbers in % of commands, mean of seeds 42 to 44.

## Does it work? Yes (0.8B, new products)

Needed on both lists: at least 90% of the missing products noticed, at most 2% false alarms.

| List | Missing products noticed | False alarms | Within the limits |
|---|---|---|---|
| Dataset | 95.3 | 1.08 | yes |
| Harder | 95.2 | 1.06 | yes |

## New products (`test`)

Wrong product taken: the product is on the list, but another one was found and not questioned.

| List | Model | Noticed | 95% by product, seed 42 | Clean | Misspelled | Conversational | Self-correcting | False alarms | False alarms, misspelled | Wrong product taken |
|---|---|---|---|---|---|---|---|---|---|---|
| Dataset | 9B | 95.4 | 92.5 to 97.7 | 95.6 | 95.4 | 95.2 | 95.4 | 0.40 | 1.58 | 0.12 |
| Dataset | 2B | 95.4 | 92.5 to 97.7 | 95.6 | 95.3 | 95.2 | 95.4 | 0.76 | 3.03 | 0.12 |
| Dataset | 0.8B | 95.3 | 92.4 to 97.6 | 95.6 | 95.1 | 95.2 | 95.4 | 1.08 | 4.33 | 0.12 |
| Dataset | 0.8B with teachers | 95.4 | 92.4 to 97.6 | 95.6 | 95.2 | 95.2 | 95.4 | 1.08 | 4.31 | 0.12 |
| Dataset | 0.8B with teachers, 535 MB | 95.4 | 92.4 to 97.6 | 95.6 | 95.2 | 95.2 | 95.4 | 1.03 | 4.14 | 0.12 |
| Dataset | 270M | 95.3 | 92.4 to 97.6 | 95.5 | 95.1 | 95.2 | 95.4 | 1.38 | 5.53 | 0.12 |
| Harder | 9B | 95.2 | 92.3 to 97.5 | 95.3 | 95.3 | 95.1 | 95.2 | 0.38 | 1.50 | 0.12 |
| Harder | 2B | 95.2 | 92.3 to 97.5 | 95.3 | 95.2 | 95.1 | 95.2 | 0.74 | 2.94 | 0.12 |
| Harder | 0.8B | 95.2 | 92.2 to 97.5 | 95.3 | 95.0 | 95.1 | 95.2 | 1.06 | 4.25 | 0.12 |
| Harder | 0.8B with teachers | 95.2 | 92.3 to 97.5 | 95.3 | 95.1 | 95.1 | 95.2 | 1.06 | 4.22 | 0.12 |
| Harder | 0.8B with teachers, 535 MB | 95.2 | 92.3 to 97.5 | 95.3 | 95.1 | 95.1 | 95.2 | 1.01 | 4.06 | 0.12 |
| Harder | 270M | 95.1 | 92.3 to 97.5 | 95.3 | 94.9 | 95.1 | 95.2 | 1.36 | 5.44 | 0.12 |

## Familiar products (`val_b`)

Wrong product taken: the product is on the list, but another one was found and not questioned.

| List | Model | Noticed | Clean | Misspelled | Conversational | Self-correcting | False alarms | False alarms, misspelled | Wrong product taken |
|---|---|---|---|---|---|---|---|---|---|
| Dataset | 9B | 96.7 | 95.3 | 95.8 | 97.8 | 97.8 | 0.10 | 0.39 | 0.25 |
| Dataset | 2B | 96.6 | 95.3 | 95.6 | 97.8 | 97.8 | 0.45 | 1.79 | 0.25 |
| Dataset | 0.8B | 96.7 | 95.3 | 95.8 | 97.8 | 97.8 | 0.38 | 1.51 | 0.25 |
| Dataset | 0.8B with teachers | 96.7 | 95.3 | 95.7 | 97.8 | 97.8 | 0.50 | 2.01 | 0.25 |
| Dataset | 0.8B with teachers, 535 MB | 96.7 | 95.3 | 95.7 | 97.8 | 97.8 | 0.57 | 2.29 | 0.25 |
| Dataset | 270M | 96.6 | 95.3 | 95.6 | 97.8 | 97.8 | 1.05 | 4.19 | 0.25 |
| Harder | 9B | 95.7 | 94.3 | 94.9 | 96.8 | 96.6 | 0.10 | 0.39 | 0.25 |
| Harder | 2B | 95.6 | 94.3 | 94.8 | 96.8 | 96.6 | 0.45 | 1.79 | 0.25 |
| Harder | 0.8B | 95.7 | 94.3 | 95.0 | 96.8 | 96.6 | 0.38 | 1.51 | 0.25 |
| Harder | 0.8B with teachers | 95.7 | 94.3 | 94.9 | 96.8 | 96.6 | 0.50 | 2.01 | 0.25 |
| Harder | 0.8B with teachers, 535 MB | 95.7 | 94.3 | 94.9 | 96.8 | 96.6 | 0.57 | 2.29 | 0.25 |
| Harder | 270M | 95.6 | 94.3 | 94.8 | 96.8 | 96.6 | 1.05 | 4.19 | 0.25 |

## Other kinds of typos (25 tuning products, 0.8B)

| List | Typo | Noticed | False alarms | Wrong product taken |
|---|---|---|---|---|
| Dataset | Two letters swapped | 96.8 | 28.10 | 2.41 |
| Dataset | Letter doubled | 97.6 | 0.00 | 2.41 |
| Dataset | Neighbouring key | 96.2 | 37.49 | 2.41 |
| Dataset | Consonant dropped | 95.0 | 3.46 | 2.41 |
| Harder | Two letters swapped | 96.8 | 28.10 | 2.41 |
| Harder | Letter doubled | 97.6 | 0.00 | 2.41 |
| Harder | Neighbouring key | 96.1 | 37.49 | 2.41 |
| Harder | Consonant dropped | 95.0 | 3.46 | 2.41 |

## Missing products that are not noticed most often (Dataset, 0.8B, all three seeds)

| Wanted, not on the list | Taken instead | Answers |
|---|---|---|
| coconut oil | coconuts | 111 |
| coconut water | coconuts | 102 |
| pretzel buns | pretzels | 93 |
| bluetooth speaker | speakers | 90 |
| cat treats | ring | 15 |
| matches | ring | 15 |
| coat hooks | ring | 12 |
| car charger | ring | 9 |
| agave syrup | ring | 9 |
| ghee | ring | 9 |
| pillowcases | ring | 6 |
| curry paste | peas | 6 |
| resistance bands | ring | 6 |
| lentils | ring | 6 |
| lint rollers | ring | 6 |

## Missing products that are not noticed most often (Harder, 0.8B, all three seeds)

| Wanted, not on the list | Taken instead | Answers |
|---|---|---|
| coconut oil | coconuts | 111 |
| coconut water | coconuts | 102 |
| pretzel buns | pretzels | 93 |
| bluetooth speaker | speakers | 90 |
| clothespins | chew clothespins | 21 |
| cat treats | ring | 15 |
| matches | ring | 15 |
| coat hooks | ring | 12 |
| car charger | ring | 9 |
| agave syrup | ring | 9 |
| ghee | ring | 9 |
| pillowcases | ring | 6 |
| curry paste | peas | 6 |
| resistance bands | ring | 6 |
| lentils | ring | 6 |
