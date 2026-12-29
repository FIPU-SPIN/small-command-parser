# Main runs

Made by `src/compare.py`. Differences in points. Intervals and p-values: seed 42, by product.

## Main test: unseen products (`test`, 1200 commands x 4)

| Model | MB | All (range over seeds) | Clean | Misspelled | Conversational | Self-correcting | Valid JSON | Wrong misspelled products that were copied | Corrected-away quantity |
|---|---|---|---|---|---|---|---|---|---|
| teacher-9b-lora-lr2e-5 | 17921 | 96.6 (95.8 to 97.0) | 97.0 | 93.4 | 97.9 | 98.1 | 100.0 | 9.0 | 0.3 |
| 2b-A | 3776 | 94.0 (93.4 to 94.7) | 95.5 | 86.9 | 98.5 | 95.3 | 100.0 | 12.9 | 0.7 |
| 2b-B | 3776 | 94.4 (94.2 to 94.7) | 96.3 | 87.3 | 98.1 | 95.7 | 100.0 | 11.2 | 0.9 |
| 2b-C | 3776 | 89.5 (89.4 to 89.8) | 98.4 | 71.0 | 96.9 | 91.9 | 100.0 | 96.3 | 2.6 |
| 2b-D | 3776 | 90.9 (90.3 to 91.2) | 96.9 | 80.0 | 95.2 | 91.5 | 100.0 | 70.4 | 3.4 |
| 2b-lora | 3776 | 95.4 (93.5 to 97.0) | 96.9 | 88.3 | 98.7 | 97.6 | 100.0 | 7.7 | 0.6 |
| 0.8b-A | 1517 | 90.1 (88.6 to 92.6) | 94.6 | 80.2 | 92.8 | 92.8 | 100.0 | 3.4 | 0.4 |
| 0.8b-B | 1517 | 93.0 (92.7 to 93.4) | 97.1 | 83.4 | 96.4 | 95.0 | 100.0 | 5.4 | 0.5 |
| 0.8b-C | 1517 | 88.4 (87.9 to 88.8) | 97.4 | 66.6 | 96.0 | 93.5 | 100.0 | 98.1 | 0.6 |
| 0.8b-D | 1517 | 89.7 (89.2 to 90.1) | 96.6 | 75.0 | 94.9 | 92.3 | 100.0 | 68.6 | 0.1 |
| 0.8b-lora | 1517 | 89.3 (88.3 to 89.8) | 93.6 | 79.4 | 91.8 | 92.4 | 100.0 | 6.6 | 1.4 |
| 270m-A | 543 | 81.2 (80.9 to 81.4) | 88.0 | 65.2 | 87.6 | 83.9 | 100.0 | 12.0 | 0.9 |
| 270m-C | 543 | 76.5 (75.2 to 77.3) | 85.1 | 57.1 | 81.9 | 81.9 | 100.0 | 85.3 | 1.0 |
| 270m-D | 543 | 77.9 (77.1 to 78.5) | 85.8 | 60.9 | 83.1 | 81.9 | 100.0 | 53.1 | 1.5 |
| 270m-lora | 543 | 78.4 (77.5 to 79.0) | 83.5 | 62.9 | 83.7 | 83.4 | 100.0 | 10.9 | 0.3 |
| Qwen4-35B-A3B-Q4_K_M, few-shot | 35521 | 92.1 | 97.8 | 82.5 | 95.8 | 92.2 | 99.6 | 77.3 | 0.0 |
| Qwen3.5-9B, few-shot | 17921 | 88.4 | 96.5 | 70.9 | 96.1 | 90.1 | 100.0 | 97.9 | 0.0 |
| Qwen3.5-2B, few-shot | 3776 | 80.4 | 91.3 | 62.7 | 91.4 | 76.2 | 99.9 | 96.2 | 4.1 |
| Qwen3.5-0.8B, few-shot | 1517 | 68.4 | 82.4 | 57.5 | 76.2 | 57.5 | 99.6 | 90.5 | 25.5 |
| gemma-3-270m-it, few-shot | 543 | 8.5 | 10.0 | 6.2 | 13.1 | 4.7 | 87.4 | 36.7 | 32.5 |

## Familiar products (`val_b`, 596 commands x 4)

| Model | MB | All (range over seeds) | Clean | Misspelled | Conversational | Self-correcting | Valid JSON | Wrong misspelled products that were copied | Corrected-away quantity |
|---|---|---|---|---|---|---|---|---|---|
| teacher-9b-lora-lr2e-5 | 17921 | 99.9 (99.9 to 99.9) | 100.0 | 99.6 | 100.0 | 100.0 | 100.0 | 0.0 | - |
| 2b-A | 3776 | 99.1 (98.9 to 99.2) | 100.0 | 96.3 | 100.0 | 100.0 | 100.0 | 10.7 | - |
| 2b-B | 3776 | 98.8 (98.7 to 98.9) | 100.0 | 95.3 | 100.0 | 100.0 | 100.0 | 12.3 | - |
| 2b-C | 3776 | 89.4 (89.3 to 89.6) | 97.1 | 72.3 | 89.6 | 98.8 | 100.0 | 97.1 | - |
| 2b-D | 3776 | 90.8 (90.5 to 91.1) | 95.5 | 77.9 | 89.8 | 99.8 | 100.0 | 78.5 | - |
| 2b-lora | 3776 | 99.7 (99.6 to 99.7) | 100.0 | 98.7 | 100.0 | 100.0 | 100.0 | 17.0 | - |
| 0.8b-A | 1517 | 99.4 (99.3 to 99.5) | 100.0 | 97.6 | 100.0 | 100.0 | 100.0 | 4.2 | - |
| 0.8b-B | 1517 | 99.1 (99.1 to 99.2) | 100.0 | 96.5 | 100.0 | 100.0 | 100.0 | 12.6 | - |
| 0.8b-C | 1517 | 89.6 (89.4 to 90.0) | 96.9 | 73.1 | 89.5 | 99.0 | 100.0 | 97.9 | - |
| 0.8b-D | 1517 | 90.8 (90.5 to 91.0) | 95.6 | 78.1 | 89.5 | 99.8 | 100.0 | 81.0 | - |
| 0.8b-lora | 1517 | 99.7 (99.6 to 99.8) | 100.0 | 98.9 | 100.0 | 100.0 | 100.0 | 0.0 | - |
| 270m-A | 543 | 96.5 (96.3 to 96.6) | 100.0 | 85.9 | 100.0 | 100.0 | 100.0 | 9.2 | - |
| 270m-C | 543 | 88.8 (88.7 to 88.8) | 97.4 | 68.7 | 89.7 | 99.3 | 100.0 | 95.5 | - |
| 270m-D | 543 | 89.2 (89.0 to 89.5) | 95.7 | 71.6 | 89.7 | 99.9 | 100.0 | 70.1 | - |
| 270m-lora | 543 | 97.6 (97.6 to 97.6) | 100.0 | 90.4 | 100.0 | 100.0 | 100.0 | 5.9 | - |
| Qwen4-35B-A3B-Q4_K_M, few-shot | 35521 | 90.4 | 94.5 | 79.7 | 89.3 | 98.2 | 98.9 | 76.2 | - |
| Qwen3.5-9B, few-shot | 17921 | 89.4 | 96.6 | 73.0 | 89.3 | 98.8 | 100.0 | 96.5 | - |
| Qwen3.5-2B, few-shot | 3776 | 78.1 | 87.9 | 54.9 | 81.4 | 88.4 | 99.7 | 95.0 | - |
| Qwen3.5-0.8B, few-shot | 1517 | 69.4 | 78.7 | 55.5 | 72.0 | 71.5 | 99.4 | 85.3 | - |
| gemma-3-270m-it, few-shot | 543 | 14.3 | 13.8 | 9.4 | 26.3 | 7.6 | 88.5 | 26.4 | - |

## Main claims (`test`, all tiers, Holm over 8)

| Hypothesis | Comparison | Difference | 95% interval | p | p (Holm) | Per seed | Claimed |
|---|---|---|---|---|---|---|---|
| H1 | 2b-B minus 2b-A | +0.60 | +0.02 to +1.14 | 0.0387 | 0.1680 | +0.60, +0.81, -0.50 | no |
| H1 | 0.8b-B minus 0.8b-A | +4.31 | +2.90 to +6.08 | 0.0001 | 0.0008 | +4.31, +0.25, +4.08 | yes |
| H4 | 2b-A minus 2b-lora | -1.65 | -2.41 to -0.86 | 0.0002 | 0.0012 | -1.65, -3.60, +1.21 | no |
| H4 | 0.8b-A minus 0.8b-lora | +0.83 | -1.24 to +3.14 | 0.4940 | 0.5435 | +0.83, +2.96, -1.25 | no |
| H4 | 270m-A minus 270m-lora | +1.92 | -0.60 to +5.03 | 0.2175 | 0.5435 | +1.92, +3.62, +2.88 | no |
| H5 | 2b-D minus 2b-C | +0.54 | -0.22 to +1.30 | 0.1812 | 0.5435 | +0.54, +1.87, +1.58 | no |
| H5 | 0.8b-D minus 0.8b-C | +0.79 | +0.06 to +1.53 | 0.0336 | 0.1680 | +0.79, +2.25, +1.06 | no |
| H5 | 270m-D minus 270m-C | +3.21 | +1.75 to +4.51 | 0.0001 | 0.0008 | +3.21, +0.21, +0.92 | yes |

## H2: students trained on labels against the fine-tuned 9B

| Test | Student | Difference | 95% interval | p | Per seed | Verdict (seed 42) |
|---|---|---|---|---|---|---|
| test | 2b | -1.75 | -2.60 to -0.77 | 0.0002 | -1.75, -3.67, -2.25 | between |
| test | 0.8b | -6.71 | -8.88 to -4.84 | 0.0001 | -6.71, -4.42, -8.35 | breaks |
| test | 270m | -14.92 | -18.17 to -12.04 | 0.0001 | -14.92, -15.90, -15.52 | breaks |
| val_b | 2b | -0.67 | -1.03 to -0.36 | 0.0003 | -0.67, -0.96, -0.80 | matches |
| val_b | 0.8b | -0.55 | -0.95 to -0.22 | 0.0023 | -0.55, -0.34, -0.59 | matches |
| val_b | 270m | -3.31 | -4.01 to -2.65 | 0.0001 | -3.31, -3.36, -3.61 | between |

## Cost of having no labels (`test`)

| Comparison | Difference | 95% interval | p | Per seed |
|---|---|---|---|---|
| 2b-C minus 2b-A | -4.33 | -5.31 to -3.35 | 0.0001 | -4.33, -4.00, -5.19 |
| 0.8b-C minus 0.8b-A | -0.75 | -3.06 to +1.91 | 0.5850 | -0.75, -4.77, +0.25 |
| 270m-C minus 270m-A | -5.67 | -8.45 to -2.52 | 0.0003 | -5.67, -4.25, -4.13 |

## Per tier (not corrected for the number of tests; misspelled commands are the tier of interest)

| Test | Comparison | Tier | Difference | 95% interval | p | McNemar p (by command) |
|---|---|---|---|---|---|---|
| test | 2b-B minus 2b-A | tier_0_clean | +1.25 | +0.59 to +2.02 | 0.0006 | 0.0003 |
| test | 2b-B minus 2b-A | tier_1_lexical | +0.75 | -0.58 to +2.04 | 0.3164 | 0.3057 |
| test | 2b-B minus 2b-A | tier_2_conversational | -0.17 | -0.81 to +0.42 | 0.7966 | 0.7744 |
| test | 2b-B minus 2b-A | tier_3_cognitive | +0.58 | -0.17 to +1.33 | 0.1936 | 0.1671 |
| test | 0.8b-B minus 0.8b-A | tier_0_clean | +4.67 | +2.95 to +6.65 | 0.0001 | 0.0000 |
| test | 0.8b-B minus 0.8b-A | tier_1_lexical | +5.33 | +3.17 to +7.75 | 0.0001 | 0.0000 |
| test | 0.8b-B minus 0.8b-A | tier_2_conversational | +3.42 | +1.86 to +5.13 | 0.0001 | 0.0000 |
| test | 0.8b-B minus 0.8b-A | tier_3_cognitive | +3.83 | +1.98 to +5.96 | 0.0001 | 0.0000 |
| test | 2b-A minus 2b-lora | tier_0_clean | -1.58 | -2.64 to -0.53 | 0.0056 | 0.0019 |
| test | 2b-A minus 2b-lora | tier_1_lexical | -2.08 | -3.99 to -0.16 | 0.0408 | 0.0134 |
| test | 2b-A minus 2b-lora | tier_2_conversational | -0.33 | -1.10 to +0.43 | 0.5187 | 0.5235 |
| test | 2b-A minus 2b-lora | tier_3_cognitive | -2.58 | -3.71 to -1.52 | 0.0001 | 0.0000 |
| test | 0.8b-A minus 0.8b-lora | tier_0_clean | +0.33 | -2.10 to +2.96 | 0.8464 | 0.7035 |
| test | 0.8b-A minus 0.8b-lora | tier_1_lexical | +2.00 | -0.26 to +4.39 | 0.1094 | 0.0338 |
| test | 0.8b-A minus 0.8b-lora | tier_2_conversational | +0.67 | -1.84 to +3.56 | 0.6869 | 0.4797 |
| test | 0.8b-A minus 0.8b-lora | tier_3_cognitive | +0.33 | -1.99 to +2.81 | 0.8461 | 0.7275 |
| test | 270m-A minus 270m-lora | tier_0_clean | +3.25 | +0.25 to +6.94 | 0.0697 | 0.0001 |
| test | 270m-A minus 270m-lora | tier_1_lexical | +2.75 | -0.09 to +5.92 | 0.0923 | 0.0043 |
| test | 270m-A minus 270m-lora | tier_2_conversational | +3.17 | +0.18 to +6.77 | 0.0645 | 0.0003 |
| test | 270m-A minus 270m-lora | tier_3_cognitive | -1.50 | -4.37 to +1.59 | 0.3693 | 0.1326 |
| test | 2b-D minus 2b-C | tier_0_clean | -2.00 | -2.93 to -1.13 | 0.0001 | 0.0000 |
| test | 2b-D minus 2b-C | tier_1_lexical | +7.42 | +5.36 to +9.54 | 0.0001 | 0.0000 |
| test | 2b-D minus 2b-C | tier_2_conversational | -1.25 | -2.00 to -0.50 | 0.0019 | 0.0026 |
| test | 2b-D minus 2b-C | tier_3_cognitive | -2.00 | -3.29 to -0.78 | 0.0033 | 0.0027 |
| test | 0.8b-D minus 0.8b-C | tier_0_clean | -1.17 | -2.04 to -0.33 | 0.0154 | 0.0125 |
| test | 0.8b-D minus 0.8b-C | tier_1_lexical | +7.50 | +5.48 to +9.62 | 0.0001 | 0.0000 |
| test | 0.8b-D minus 0.8b-C | tier_2_conversational | -1.33 | -2.18 to -0.53 | 0.0034 | 0.0015 |
| test | 0.8b-D minus 0.8b-C | tier_3_cognitive | -1.83 | -3.29 to -0.51 | 0.0116 | 0.0009 |
| test | 270m-D minus 270m-C | tier_0_clean | +1.75 | +0.17 to +3.23 | 0.0347 | 0.0086 |
| test | 270m-D minus 270m-C | tier_1_lexical | +5.08 | +3.09 to +7.02 | 0.0001 | 0.0000 |
| test | 270m-D minus 270m-C | tier_2_conversational | +3.33 | +1.51 to +5.06 | 0.0003 | 0.0000 |
| test | 270m-D minus 270m-C | tier_3_cognitive | +2.67 | +0.59 to +4.68 | 0.0121 | 0.0024 |
| test | 2b-C minus 2b-A | tier_0_clean | +2.58 | +1.41 to +3.77 | 0.0001 | 0.0001 |
| test | 2b-C minus 2b-A | tier_1_lexical | -14.83 | -17.71 to -12.04 | 0.0001 | 0.0000 |
| test | 2b-C minus 2b-A | tier_2_conversational | -2.08 | -3.01 to -1.20 | 0.0001 | 0.0000 |
| test | 2b-C minus 2b-A | tier_3_cognitive | -3.00 | -4.47 to -1.54 | 0.0004 | 0.0000 |
| test | 0.8b-C minus 0.8b-A | tier_0_clean | +4.50 | +1.96 to +7.32 | 0.0007 | 0.0000 |
| test | 0.8b-C minus 0.8b-A | tier_1_lexical | -13.25 | -17.02 to -9.14 | 0.0001 | 0.0000 |
| test | 0.8b-C minus 0.8b-A | tier_2_conversational | +3.67 | +1.29 to +6.37 | 0.0046 | 0.0001 |
| test | 0.8b-C minus 0.8b-A | tier_3_cognitive | +2.08 | -0.44 to +4.84 | 0.1447 | 0.0567 |
| test | 270m-C minus 270m-A | tier_0_clean | -3.33 | -6.45 to +0.00 | 0.0532 | 0.0103 |
| test | 270m-C minus 270m-A | tier_1_lexical | -10.00 | -13.71 to -6.15 | 0.0001 | 0.0000 |
| test | 270m-C minus 270m-A | tier_2_conversational | -7.00 | -10.45 to -3.13 | 0.0003 | 0.0000 |
| test | 270m-C minus 270m-A | tier_3_cognitive | -2.33 | -5.89 to +1.41 | 0.2331 | 0.1189 |
| test | 2b-A minus teacher-9b-lora-lr2e-5 | tier_0_clean | -0.25 | -1.21 to +0.77 | 0.7451 | 0.7201 |
| test | 2b-A minus teacher-9b-lora-lr2e-5 | tier_1_lexical | -5.17 | -7.21 to -3.14 | 0.0001 | 0.0000 |
| test | 2b-A minus teacher-9b-lora-lr2e-5 | tier_2_conversational | +0.92 | -0.33 to +2.33 | 0.2178 | 0.1439 |
| test | 2b-A minus teacher-9b-lora-lr2e-5 | tier_3_cognitive | -2.50 | -3.67 to -1.36 | 0.0001 | 0.0002 |
| test | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_0_clean | -3.00 | -5.45 to -0.76 | 0.0135 | 0.0003 |
| test | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_1_lexical | -12.67 | -15.79 to -9.76 | 0.0001 | 0.0000 |
| test | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_2_conversational | -4.83 | -7.10 to -2.85 | 0.0001 | 0.0000 |
| test | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_3_cognitive | -6.33 | -8.73 to -4.28 | 0.0001 | 0.0000 |
| test | 270m-A minus teacher-9b-lora-lr2e-5 | tier_0_clean | -8.50 | -12.00 to -5.41 | 0.0001 | 0.0000 |
| test | 270m-A minus teacher-9b-lora-lr2e-5 | tier_1_lexical | -25.67 | -29.41 to -22.07 | 0.0001 | 0.0000 |
| test | 270m-A minus teacher-9b-lora-lr2e-5 | tier_2_conversational | -10.00 | -13.86 to -6.59 | 0.0001 | 0.0000 |
| test | 270m-A minus teacher-9b-lora-lr2e-5 | tier_3_cognitive | -15.50 | -19.20 to -12.23 | 0.0001 | 0.0000 |
| val_b | 2b-B minus 2b-A | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-B minus 2b-A | tier_1_lexical | -1.34 | -2.56 to -0.33 | 0.0338 | 0.0215 |
| val_b | 2b-B minus 2b-A | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-B minus 2b-A | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-B minus 0.8b-A | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-B minus 0.8b-A | tier_1_lexical | -1.01 | -2.33 to +0.33 | 0.2058 | 0.2101 |
| val_b | 0.8b-B minus 0.8b-A | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-B minus 0.8b-A | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-A minus 2b-lora | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-A minus 2b-lora | tier_1_lexical | -1.51 | -2.62 to -0.50 | 0.0127 | 0.0117 |
| val_b | 2b-A minus 2b-lora | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-A minus 2b-lora | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-A minus 0.8b-lora | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-A minus 0.8b-lora | tier_1_lexical | -1.17 | -2.54 to -0.16 | 0.1049 | 0.0391 |
| val_b | 0.8b-A minus 0.8b-lora | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-A minus 0.8b-lora | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 270m-A minus 270m-lora | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 270m-A minus 270m-lora | tier_1_lexical | -4.19 | -6.16 to -2.27 | 0.0001 | 0.0000 |
| val_b | 270m-A minus 270m-lora | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 270m-A minus 270m-lora | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-D minus 2b-C | tier_0_clean | -1.01 | -2.66 to +0.53 | 0.3046 | 0.3075 |
| val_b | 2b-D minus 2b-C | tier_1_lexical | +4.53 | +1.40 to +7.58 | 0.0060 | 0.0055 |
| val_b | 2b-D minus 2b-C | tier_2_conversational | +0.17 | -1.29 to +1.62 | 1.0000 | 1.0000 |
| val_b | 2b-D minus 2b-C | tier_3_cognitive | +1.17 | +0.36 to +2.11 | 0.0157 | 0.0391 |
| val_b | 0.8b-D minus 0.8b-C | tier_0_clean | -0.84 | -2.45 to +0.68 | 0.4012 | 0.4049 |
| val_b | 0.8b-D minus 0.8b-C | tier_1_lexical | +5.20 | +1.95 to +8.47 | 0.0018 | 0.0024 |
| val_b | 0.8b-D minus 0.8b-C | tier_2_conversational | -0.50 | -2.17 to +1.18 | 0.7000 | 0.6900 |
| val_b | 0.8b-D minus 0.8b-C | tier_3_cognitive | +0.67 | -0.17 to +1.63 | 0.2851 | 0.2891 |
| val_b | 270m-D minus 270m-C | tier_0_clean | -2.01 | -3.50 to -0.64 | 0.0107 | 0.0118 |
| val_b | 270m-D minus 270m-C | tier_1_lexical | +2.68 | +0.00 to +5.31 | 0.0658 | 0.0640 |
| val_b | 270m-D minus 270m-C | tier_2_conversational | -0.17 | -1.71 to +1.34 | 1.0000 | 1.0000 |
| val_b | 270m-D minus 270m-C | tier_3_cognitive | +0.67 | +0.16 to +1.38 | 0.1264 | 0.1250 |
| val_b | 2b-C minus 2b-A | tier_0_clean | -3.52 | -4.96 to -2.19 | 0.0001 | 0.0000 |
| val_b | 2b-C minus 2b-A | tier_1_lexical | -24.16 | -27.80 to -20.58 | 0.0001 | 0.0000 |
| val_b | 2b-C minus 2b-A | tier_2_conversational | -10.57 | -12.83 to -8.30 | 0.0001 | 0.0000 |
| val_b | 2b-C minus 2b-A | tier_3_cognitive | -1.34 | -2.32 to -0.51 | 0.0081 | 0.0078 |
| val_b | 0.8b-C minus 0.8b-A | tier_0_clean | -3.52 | -5.00 to -2.15 | 0.0001 | 0.0000 |
| val_b | 0.8b-C minus 0.8b-A | tier_1_lexical | -24.66 | -28.10 to -21.40 | 0.0001 | 0.0000 |
| val_b | 0.8b-C minus 0.8b-A | tier_2_conversational | -10.57 | -12.81 to -8.32 | 0.0001 | 0.0000 |
| val_b | 0.8b-C minus 0.8b-A | tier_3_cognitive | -1.01 | -1.85 to -0.33 | 0.0296 | 0.0312 |
| val_b | 270m-C minus 270m-A | tier_0_clean | -2.52 | -3.81 to -1.37 | 0.0002 | 0.0001 |
| val_b | 270m-C minus 270m-A | tier_1_lexical | -17.79 | -20.98 to -14.79 | 0.0001 | 0.0000 |
| val_b | 270m-C minus 270m-A | tier_2_conversational | -10.40 | -12.62 to -8.19 | 0.0001 | 0.0000 |
| val_b | 270m-C minus 270m-A | tier_3_cognitive | -0.67 | -1.38 to -0.16 | 0.1264 | 0.1250 |
| val_b | 2b-A minus teacher-9b-lora-lr2e-5 | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-A minus teacher-9b-lora-lr2e-5 | tier_1_lexical | -2.68 | -4.10 to -1.43 | 0.0003 | 0.0000 |
| val_b | 2b-A minus teacher-9b-lora-lr2e-5 | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 2b-A minus teacher-9b-lora-lr2e-5 | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_1_lexical | -2.18 | -3.79 to -0.87 | 0.0023 | 0.0002 |
| val_b | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 0.8b-A minus teacher-9b-lora-lr2e-5 | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 270m-A minus teacher-9b-lora-lr2e-5 | tier_0_clean | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 270m-A minus teacher-9b-lora-lr2e-5 | tier_1_lexical | -13.26 | -16.03 to -10.59 | 0.0001 | 0.0000 |
| val_b | 270m-A minus teacher-9b-lora-lr2e-5 | tier_2_conversational | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
| val_b | 270m-A minus teacher-9b-lora-lr2e-5 | tier_3_cognitive | +0.00 | +0.00 to +0.00 | 1.0000 | 1.0000 |
