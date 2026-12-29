# A list of the shop's products

Made by `src/product_list.py` from saved answers. Rules fixed before scoring (`docs/rules.md`). The model gives action and quantity, the list gives the product. Right answers in %, differences in points, mean of seeds 42 to 44 unless stated otherwise.

## The three claims: with the list minus without, misspelled commands of new products

| Model | Mean over all seeds | 95% over seeds | Per seed | Seed 42 (95% by product) | p (Holm) | Result |
|---|---|---|---|---|---|---|
| 2B | +6.75 | +6.00 to +7.50 | +6.8, +7.0, +6.4 | +6.83 (+5.29 to +8.47) | 0.0003 | claimed |
| 0.8B | +11.43 | +10.68 to +12.17 | +11.8, +12.0, +10.7, +11.5, +10.7, +12.2, +10.0, +12.6 | +11.83 (+9.09 to +14.90) | 0.0003 | claimed |
| 270M | +20.31 | +19.33 to +21.28 | +20.0, +20.8, +20.2 | +20.00 (+16.64 to +23.41) | 0.0003 | claimed |

## Smallest file at most 5 points below the fine-tuned 16-bit 9B without a list (`test`)

| List | Commands | File | MB | Difference to the 9B |
|---|---|---|---|---|
| none | All | 0.8B with teachers, Q4_K_M | 535 | -4.06 |
| none | Clean | 0.8B with teachers, IQ3_XXS | 405 | -4.06 |
| none | Misspelled | 9B, IQ3_XXS | 4011 | -1.22 |
| none | Conversational | 0.8B with teachers, IQ3_XXS | 405 | -4.83 |
| none | Self-correcting | 0.8B with teachers, Q4_K_M | 535 | -4.06 |
| Dataset | All | 0.8B, IQ3_XXS | 405 | -4.81 |
| Dataset | Clean | 270M, Q8_0 | 292 | -3.19 |
| Dataset | Misspelled | 0.8B, IQ3_XXS | 405 | -4.92 |
| Dataset | Conversational | 270M, Q8_0 | 292 | -4.69 |
| Dataset | Self-correcting | 0.8B, Q4_K_M | 535 | -4.11 |
| Longer | All | 0.8B with teachers, IQ3_XXS | 405 | -4.03 |
| Longer | Clean | 270M, Q8_0 | 292 | -3.19 |
| Longer | Misspelled | 0.8B, Q4_K_M | 535 | -2.39 |
| Longer | Conversational | 270M, Q8_0 | 292 | -4.69 |
| Longer | Self-correcting | 0.8B, Q4_K_M | 535 | -4.11 |
| Harder | All | 0.8B, IQ3_XXS | 405 | -4.83 |
| Harder | Clean | 270M, Q8_0 | 292 | -3.19 |
| Harder | Misspelled | 0.8B, IQ3_XXS | 405 | -5.00 |
| Harder | Conversational | 270M, Q8_0 | 292 | -4.69 |
| Harder | Self-correcting | 0.8B, Q4_K_M | 535 | -4.11 |

## Smallest file at most 5 points below the fine-tuned 16-bit 9B with the same list (`test`)

| List | Commands | File | MB | Difference to the 9B |
|---|---|---|---|---|
| none | All | 0.8B with teachers, Q4_K_M | 535 | -4.06 |
| none | Clean | 0.8B with teachers, IQ3_XXS | 405 | -4.06 |
| none | Misspelled | 9B, IQ3_XXS | 4011 | -1.22 |
| none | Conversational | 0.8B with teachers, IQ3_XXS | 405 | -4.83 |
| none | Self-correcting | 0.8B with teachers, Q4_K_M | 535 | -4.06 |
| Dataset | All | 0.8B with teachers, IQ3_XXS | 405 | -4.97 |
| Dataset | Clean | 270M, Q8_0 | 292 | -3.72 |
| Dataset | Misspelled | 0.8B, Q4_K_M | 535 | -4.64 |
| Dataset | Conversational | 0.8B with teachers, IQ3_XXS | 405 | -2.19 |
| Dataset | Self-correcting | 0.8B, Q4_K_M | 535 | -4.58 |
| Longer | All | 0.8B with teachers, IQ3_XXS | 405 | -4.96 |
| Longer | Clean | 270M, Q8_0 | 292 | -3.72 |
| Longer | Misspelled | 0.8B, Q4_K_M | 535 | -4.64 |
| Longer | Conversational | 0.8B with teachers, IQ3_XXS | 405 | -2.19 |
| Longer | Self-correcting | 0.8B, Q4_K_M | 535 | -4.58 |
| Harder | All | 0.8B with teachers, IQ3_XXS | 405 | -4.97 |
| Harder | Clean | 270M, Q8_0 | 292 | -3.72 |
| Harder | Misspelled | 0.8B, Q4_K_M | 535 | -4.64 |
| Harder | Conversational | 0.8B with teachers, IQ3_XXS | 405 | -2.19 |
| Harder | Self-correcting | 0.8B, Q4_K_M | 535 | -4.58 |

## How often the list finds the right product (no model)

| List (names) | Products | All | Clean | Misspelled | Conversational | Self-correcting |
|---|---|---|---|---|---|---|
| Dataset (426) | new | 99.8 | 100.0 | 99.0 | 100.0 | 100.0 |
| Longer (1426) | new | 99.6 | 100.0 | 98.2 | 100.0 | 100.0 |
| Harder (1426) | new | 99.7 | 100.0 | 98.9 | 100.0 | 100.0 |
| Dataset (426) | familiar | 99.6 | 99.8 | 98.7 | 100.0 | 100.0 |
| Longer (1426) | familiar | 99.6 | 99.8 | 98.5 | 100.0 | 100.0 |
| Harder (1426) | familiar | 99.6 | 99.8 | 98.7 | 100.0 | 100.0 |

## What is wrong, in % of all answers (`test`, 16-bit)

Action, quantity and product come from the model alone; the last column is the list's product. An answer can have more than one mistake.

| Model | No valid JSON | Action | Quantity | Product | Product, from the list |
|---|---|---|---|---|---|
| 9B | 0.00 | 1.88 | 0.29 | 1.40 | 0.25 |
| 2B | 0.00 | 3.22 | 0.69 | 2.31 | 0.25 |
| 2B with teachers | 0.00 | 2.61 | 0.75 | 2.56 | 0.25 |
| 0.8B | 0.00 | 4.27 | 1.04 | 5.13 | 0.25 |
| 0.8B with teachers | 0.00 | 2.56 | 0.90 | 3.88 | 0.25 |
| 270M | 0.00 | 6.86 | 2.31 | 11.27 | 0.25 |

## New products (`test`): without a list to with the dataset list

| Model | Format | MB | All | Clean | Misspelled | Conversational | Self-correcting | All, longer list | All, harder list |
|---|---|---|---|---|---|---|---|---|---|
| 9B | 16-bit | 17921 | 96.6 to 97.7 | 97.0 to 97.5 | 93.4 to 96.4 | 97.9 to 98.4 | 98.1 to 98.5 | 97.5 | 97.7 |
| 9B | Q8_0 | 9528 | 96.5 to 97.7 | 97.0 to 97.5 | 93.4 to 96.5 | 97.9 to 98.3 | 97.9 to 98.4 | 97.5 | 97.7 |
| 9B | Q4_K_M | 5681 | 97.2 to 98.3 | 97.7 to 98.2 | 93.6 to 96.8 | 98.9 to 99.2 | 98.8 to 99.1 | 98.1 | 98.3 |
| 9B | IQ3_XXS | 4011 | 96.4 to 98.3 | 97.8 to 98.7 | 92.2 to 97.1 | 97.8 to 98.7 | 97.6 to 98.6 | 98.1 | 98.3 |
| 9B | IQ2_M | 3705 | 92.8 to 95.5 | 94.1 to 95.6 | 87.8 to 93.7 | 95.4 to 97.0 | 94.1 to 95.8 | 95.3 | 95.5 |
| 2B | 16-bit | 3776 | 94.0 to 95.9 | 95.5 to 95.7 | 86.9 to 93.6 | 98.5 to 98.6 | 95.3 to 95.6 | 95.7 | 95.9 |
| 2B | Q8_0 | 2012 | 93.9 to 95.7 | 95.2 to 95.5 | 86.8 to 93.4 | 98.2 to 98.4 | 95.2 to 95.5 | 95.5 | 95.7 |
| 2B | Q4_K_M | 1285 | 94.8 to 96.8 | 98.2 to 98.6 | 87.6 to 94.9 | 97.8 to 98.1 | 95.5 to 95.8 | 96.6 | 96.8 |
| 2B | IQ3_XXS | 941 | 90.0 to 94.8 | 96.7 to 99.2 | 82.5 to 93.8 | 96.2 to 99.4 | 84.4 to 86.9 | 94.6 | 94.8 |
| 2B with teachers | 16-bit | 3776 | 94.4 to 96.4 | 96.3 to 96.8 | 87.3 to 94.1 | 98.1 to 98.6 | 95.7 to 96.2 | 96.2 | 96.4 |
| 2B with teachers | Q8_0 | 2012 | 94.4 to 96.5 | 96.4 to 96.9 | 87.2 to 94.1 | 98.1 to 98.6 | 95.7 to 96.3 | 96.3 | 96.5 |
| 2B with teachers | Q4_K_M | 1285 | 94.5 to 96.7 | 98.1 to 98.5 | 87.3 to 94.6 | 97.7 to 98.2 | 94.8 to 95.3 | 96.5 | 96.6 |
| 2B with teachers | IQ3_XXS | 941 | 90.1 to 95.2 | 96.5 to 99.3 | 82.6 to 94.3 | 96.3 to 99.3 | 85.0 to 87.7 | 95.0 | 95.1 |
| 0.8B | 16-bit | 1517 | 90.1 to 94.6 | 94.6 to 96.8 | 80.2 to 91.7 | 92.8 to 94.9 | 92.8 to 94.8 | 94.4 | 94.5 |
| 0.8B | Q8_0 | 812 | 90.1 to 94.6 | 94.7 to 96.8 | 80.3 to 91.8 | 92.7 to 94.9 | 92.6 to 94.8 | 94.4 | 94.6 |
| 0.8B | Q4_K_M | 535 | 90.4 to 94.4 | 95.1 to 96.8 | 80.6 to 91.8 | 93.3 to 94.9 | 92.5 to 93.9 | 94.2 | 94.3 |
| 0.8B | IQ3_XXS | 405 | 84.7 to 91.8 | 89.9 to 94.7 | 73.9 to 88.5 | 88.7 to 93.3 | 86.1 to 90.6 | 91.6 | 91.8 |
| 0.8B with teachers | 16-bit | 1517 | 93.0 to 96.4 | 97.1 to 98.1 | 83.4 to 93.7 | 96.4 to 97.6 | 95.0 to 96.0 | 96.2 | 96.3 |
| 0.8B with teachers | Q8_0 | 812 | 93.0 to 96.4 | 97.0 to 98.1 | 83.6 to 93.7 | 96.3 to 97.6 | 95.1 to 96.1 | 96.2 | 96.4 |
| 0.8B with teachers | Q4_K_M | 535 | 92.5 to 95.6 | 97.0 to 97.6 | 83.0 to 93.1 | 96.2 to 97.2 | 94.0 to 94.6 | 95.4 | 95.6 |
| 0.8B with teachers | IQ3_XXS | 405 | 87.4 to 92.7 | 92.9 to 95.6 | 75.3 to 87.9 | 93.1 to 96.2 | 88.3 to 91.3 | 92.6 | 92.7 |
| 270M | 16-bit | 543 | 81.2 to 90.9 | 88.0 to 94.3 | 65.2 to 85.5 | 87.6 to 93.8 | 83.9 to 89.9 | 90.7 | 90.8 |
| 270M | Q8_0 | 292 | 80.6 to 90.4 | 87.5 to 93.8 | 64.8 to 85.2 | 86.9 to 93.2 | 83.2 to 89.2 | 90.2 | 90.3 |
| 270M | Q4_K_M | 253 | 75.9 to 86.6 | 82.8 to 90.2 | 60.6 to 81.6 | 82.2 to 89.4 | 78.0 to 85.1 | 86.4 | 86.5 |
| 270M | IQ3_XXS | 236 | 59.7 to 76.5 | 69.6 to 84.9 | 47.0 to 74.2 | 59.4 to 71.2 | 62.7 to 75.6 | 76.3 | 76.5 |

## Familiar products (`val_b`): without a list to with the dataset list

| Model | Format | MB | All | Clean | Misspelled | Conversational | Self-correcting | All, longer list | All, harder list |
|---|---|---|---|---|---|---|---|---|---|
| 9B | 16-bit | 17921 | 99.9 to 99.6 | 100.0 to 99.8 | 99.6 to 98.7 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 9B | Q8_0 | 9528 | 99.9 to 99.6 | 100.0 to 99.8 | 99.7 to 98.7 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 9B | Q4_K_M | 5681 | 99.9 to 99.6 | 100.0 to 99.8 | 99.6 to 98.7 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 9B | IQ3_XXS | 4011 | 99.7 to 99.6 | 100.0 to 99.8 | 99.2 to 98.7 | 100.0 to 100.0 | 99.7 to 99.7 | 99.5 | 99.6 |
| 9B | IQ2_M | 3705 | 99.7 to 99.6 | 100.0 to 99.8 | 98.8 to 98.7 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 2B | 16-bit | 3776 | 99.1 to 99.5 | 100.0 to 99.8 | 96.3 to 98.0 | 100.0 to 100.0 | 100.0 to 100.0 | 99.4 | 99.5 |
| 2B | Q8_0 | 2012 | 99.0 to 99.4 | 100.0 to 99.8 | 96.2 to 97.9 | 100.0 to 100.0 | 100.0 to 100.0 | 99.4 | 99.4 |
| 2B | Q4_K_M | 1285 | 99.0 to 99.5 | 100.0 to 99.8 | 96.2 to 98.1 | 100.0 to 100.0 | 100.0 to 100.0 | 99.4 | 99.5 |
| 2B | IQ3_XXS | 941 | 95.8 to 97.2 | 99.4 to 99.3 | 90.4 to 96.0 | 99.4 to 99.6 | 93.9 to 93.9 | 97.2 | 97.2 |
| 2B with teachers | 16-bit | 3776 | 98.8 to 99.4 | 100.0 to 99.8 | 95.3 to 97.9 | 100.0 to 100.0 | 100.0 to 100.0 | 99.4 | 99.4 |
| 2B with teachers | Q8_0 | 2012 | 98.9 to 99.4 | 100.0 to 99.8 | 95.5 to 97.9 | 100.0 to 100.0 | 100.0 to 100.0 | 99.4 | 99.4 |
| 2B with teachers | Q4_K_M | 1285 | 98.9 to 99.4 | 100.0 to 99.8 | 95.7 to 97.9 | 100.0 to 100.0 | 100.0 to 100.0 | 99.4 | 99.4 |
| 2B with teachers | IQ3_XXS | 941 | 96.0 to 97.5 | 99.7 to 99.7 | 90.7 to 96.4 | 99.2 to 99.4 | 94.5 to 94.6 | 97.5 | 97.5 |
| 0.8B | 16-bit | 1517 | 99.4 to 99.6 | 100.0 to 99.8 | 97.6 to 98.6 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 0.8B | Q8_0 | 812 | 99.4 to 99.6 | 100.0 to 99.8 | 97.7 to 98.6 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 0.8B | Q4_K_M | 535 | 99.4 to 99.6 | 100.0 to 99.8 | 97.6 to 98.6 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 0.8B | IQ3_XXS | 405 | 97.3 to 97.9 | 98.4 to 98.3 | 93.2 to 95.3 | 99.8 to 100.0 | 97.8 to 97.9 | 97.8 | 97.9 |
| 0.8B with teachers | 16-bit | 1517 | 99.1 to 99.6 | 100.0 to 99.8 | 96.5 to 98.6 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 0.8B with teachers | Q8_0 | 812 | 99.1 to 99.6 | 100.0 to 99.8 | 96.4 to 98.5 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 0.8B with teachers | Q4_K_M | 535 | 99.0 to 99.6 | 100.0 to 99.8 | 95.9 to 98.7 | 100.0 to 100.0 | 100.0 to 100.0 | 99.6 | 99.6 |
| 0.8B with teachers | IQ3_XXS | 405 | 96.7 to 97.5 | 99.2 to 99.1 | 88.8 to 92.2 | 98.8 to 98.9 | 99.9 to 100.0 | 97.5 | 97.5 |
| 270M | 16-bit | 543 | 96.5 to 98.6 | 100.0 to 99.8 | 85.9 to 94.5 | 100.0 to 100.0 | 100.0 to 100.0 | 98.5 | 98.6 |
| 270M | Q8_0 | 292 | 96.5 to 98.6 | 100.0 to 99.8 | 86.0 to 94.6 | 100.0 to 100.0 | 100.0 to 100.0 | 98.6 | 98.6 |
| 270M | Q4_K_M | 253 | 96.3 to 98.5 | 100.0 to 99.8 | 85.1 to 94.2 | 99.9 to 100.0 | 100.0 to 100.0 | 98.5 | 98.5 |
| 270M | IQ3_XXS | 236 | 89.1 to 94.3 | 96.5 to 99.1 | 76.1 to 89.6 | 89.0 to 91.6 | 94.6 to 96.9 | 94.3 | 94.3 |

## Added afterwards: other kinds of typos (25 tuning products, 0.8B, every name has one typo)

| List | All | Two letters swapped | Letter doubled | Neighbouring key | Consonant dropped |
|---|---|---|---|---|---|
| none | 56.0 | 54.0 | 82.6 | 44.7 | 42.8 |
| Dataset | 97.2 | 96.8 | 97.6 | 96.7 | 97.6 |
| Longer | 96.3 | 95.0 | 97.6 | 94.9 | 97.6 |
| Harder | 97.2 | 96.8 | 97.6 | 96.7 | 97.6 |
