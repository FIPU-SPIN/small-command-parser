# Lenient score: copied misspellings count as right

Made by `src/copied.py` from saved answers. Rules: `docs/rules.md`. Strict: a product name must be spelled correctly. Lenient: on misspelled commands a damaged name copied whole from the command also counts, if action and quantity are right. Mean of seeds 42 to 44, one run for models that were only prompted. **Made after the strict scores were seen; decides no hypothesis.**

## New products (`test`), right answers in %

| Model | All, strict | All, lenient | Misspelled, strict | Misspelled, lenient | Misspelled errors that are only a copy, % |
|---|---|---|---|---|---|
| teacher-9b-lora-lr2e-5 | 96.6 | 96.6 | 93.4 | 93.6 | 2 |
| 2b-A | 94.0 | 94.2 | 86.9 | 87.3 | 3 |
| 2b-B | 94.4 | 94.5 | 87.3 | 87.8 | 4 |
| 2b-C | 89.5 | 94.1 | 71.0 | 89.3 | 63 |
| 2b-D | 90.9 | 92.6 | 80.0 | 86.9 | 34 |
| 2b-lora | 95.4 | 95.5 | 88.3 | 88.7 | 3 |
| 0.8b-A | 90.1 | 90.2 | 80.2 | 80.4 | 1 |
| 0.8b-B | 93.0 | 93.1 | 83.4 | 83.7 | 2 |
| 0.8b-C | 88.4 | 93.1 | 66.6 | 85.6 | 57 |
| 0.8b-D | 89.7 | 91.8 | 75.0 | 83.2 | 33 |
| 0.8b-lora | 89.3 | 89.3 | 79.4 | 79.7 | 2 |
| 270m-A | 81.2 | 81.3 | 65.2 | 65.8 | 2 |
| 270m-C | 76.5 | 80.3 | 57.1 | 72.4 | 36 |
| 270m-D | 77.9 | 79.9 | 60.9 | 68.8 | 20 |
| 270m-lora | 78.4 | 78.5 | 62.9 | 63.3 | 1 |
| Qwen4-35B-A3B-Q4_K_M, only prompted | 92.1 | 93.8 | 82.5 | 89.4 | 40 |
| Qwen3.5-9B, only prompted | 88.4 | 92.8 | 70.9 | 88.6 | 61 |
| Qwen3.5-2B, only prompted | 80.4 | 84.1 | 62.7 | 77.3 | 39 |
| Qwen3.5-0.8B, only prompted | 68.4 | 71.6 | 57.5 | 70.4 | 30 |
| gemma-3-270m-it, only prompted | 8.5 | 8.6 | 6.2 | 6.6 | 0 |

## Familiar products (`val_b`), right answers in %

| Model | All, strict | All, lenient | Misspelled, strict | Misspelled, lenient | Misspelled errors that are only a copy, % |
|---|---|---|---|---|---|
| teacher-9b-lora-lr2e-5 | 99.9 | 99.9 | 99.6 | 99.6 | 0 |
| 2b-A | 99.1 | 99.2 | 96.3 | 96.6 | 9 |
| 2b-B | 98.8 | 99.0 | 95.3 | 95.8 | 11 |
| 2b-C | 89.4 | 93.6 | 72.3 | 88.8 | 59 |
| 2b-D | 90.8 | 92.5 | 77.9 | 84.7 | 31 |
| 2b-lora | 99.7 | 99.7 | 98.7 | 98.9 | 17 |
| 0.8b-A | 99.4 | 99.4 | 97.6 | 97.7 | 5 |
| 0.8b-B | 99.1 | 99.2 | 96.5 | 96.9 | 13 |
| 0.8b-C | 89.6 | 93.6 | 73.1 | 89.0 | 59 |
| 0.8b-D | 90.8 | 92.5 | 78.1 | 85.0 | 32 |
| 0.8b-lora | 99.7 | 99.7 | 98.9 | 98.9 | 0 |
| 270m-A | 96.5 | 96.6 | 85.9 | 86.6 | 5 |
| 270m-C | 88.8 | 93.0 | 68.7 | 85.5 | 53 |
| 270m-D | 89.2 | 91.4 | 71.6 | 80.1 | 30 |
| 270m-lora | 97.6 | 97.7 | 90.4 | 90.8 | 4 |
| Qwen4-35B-A3B-Q4_K_M, only prompted | 90.4 | 91.4 | 79.7 | 83.9 | 21 |
| Qwen3.5-9B, only prompted | 89.4 | 93.0 | 73.0 | 87.2 | 53 |
| Qwen3.5-2B, only prompted | 78.1 | 81.4 | 54.9 | 67.8 | 29 |
| Qwen3.5-0.8B, only prompted | 69.4 | 72.1 | 55.5 | 66.4 | 25 |
| gemma-3-270m-it, only prompted | 14.3 | 14.4 | 9.4 | 10.1 | 1 |

## Comparisons on new products (`test`), all four kinds of command, points

|  | Comparison | Strict | Per seed | 95% by product, seed 42 | Lenient | Per seed | 95% by product, seed 42 |
|---|---|---|---|---|---|---|---|
| H1 | 2b-B minus 2b-A | +0.31 | +0.60, +0.81, -0.50 | +0.02 to +1.14 | +0.33 | +0.60, +0.83, -0.46 | +0.02 to +1.14 |
| H1 | 0.8b-B minus 0.8b-A | +2.88 | +4.31, +0.25, +4.08 | +2.90 to +6.08 | +2.90 | +4.33, +0.27, +4.08 | +2.92 to +6.10 |
| H4 | 2b-A minus 2b-lora | -1.35 | -1.65, -3.60, +1.21 | -2.41 to -0.86 | -1.33 | -1.62, -3.58, +1.21 | -2.38 to -0.84 |
| H4 | 0.8b-A minus 0.8b-lora | +0.85 | +0.83, +2.96, -1.25 | -1.24 to +3.14 | +0.81 | +0.79, +2.94, -1.29 | -1.29 to +3.09 |
| H4 | 270m-A minus 270m-lora | +2.81 | +1.92, +3.62, +2.88 | -0.60 to +5.03 | +2.85 | +1.92, +3.71, +2.92 | -0.61 to +5.04 |
| H5 | 2b-D minus 2b-C | +1.33 | +0.54, +1.87, +1.58 | -0.22 to +1.30 | -1.52 | -2.00, -1.19, -1.38 | -2.68 to -1.35 |
| H5 | 0.8b-D minus 0.8b-C | +1.37 | +0.79, +2.25, +1.06 | +0.06 to +1.53 | -1.35 | -1.90, -0.54, -1.62 | -2.58 to -1.21 |
| H5 | 270m-D minus 270m-C | +1.44 | +3.21, +0.21, +0.92 | +1.75 to +4.51 | -0.41 | +1.42, -1.50, -1.15 | -0.06 to +2.74 |
| H3 | teacher-9b-lora-lr2e-5-IQ2_M minus 2b-A | -1.22 | -1.33, -0.67, -1.65 | -3.03 to +0.02 | -1.28 | -1.44, -0.73, -1.67 | -3.15 to -0.06 |
| H3 | 2b-A-Q4_K_M minus 0.8b-A | +4.67 | +5.85, +2.17, +5.98 | +3.96 to +8.06 | +4.72 | +5.94, +2.19, +6.04 | +4.05 to +8.13 |
| H3 | 0.8b-A-Q4_K_M minus 270m-A | +9.20 | +8.42, +11.60, +7.58 | +4.89 to +12.24 | +9.14 | +8.40, +11.52, +7.50 | +4.87 to +12.22 |
| No labels: 9B's answers minus labels | 2b-C minus 2b-A | -4.51 | -4.33, -4.00, -5.19 | -5.31 to -3.35 | -0.04 | -0.21, +0.67, -0.58 | -1.13 to +0.74 |
| No labels: 9B's answers minus labels | 0.8b-C minus 0.8b-A | -1.76 | -0.75, -4.77, +0.25 | -3.06 to +1.91 | +2.96 | +3.90, -0.02, +5.00 | +1.66 to +6.46 |
| No labels: 9B's answers minus labels | 270m-C minus 270m-A | -4.68 | -5.67, -4.25, -4.13 | -8.45 to -2.52 | -1.00 | -2.02, -0.73, -0.25 | -4.86 to +1.16 |
| Student minus the fine-tuned 9B | 2b-A minus teacher-9b-lora-lr2e-5 | -2.56 | -1.75, -3.67, -2.25 | -2.60 to -0.77 | -2.48 | -1.65, -3.58, -2.21 | -2.49 to -0.65 |
| Student minus the fine-tuned 9B | 0.8b-A minus teacher-9b-lora-lr2e-5 | -6.49 | -6.71, -4.42, -8.35 | -8.88 to -4.84 | -6.48 | -6.71, -4.37, -8.35 | -8.88 to -4.84 |
| Student minus the fine-tuned 9B | 270m-A minus teacher-9b-lora-lr2e-5 | -15.44 | -14.92, -15.90, -15.52 | -18.17 to -12.04 | -15.33 | -14.85, -15.73, -15.42 | -18.12 to -11.99 |
| Student minus the 9B only prompted | 2b-A minus Qwen3.5-9B | +5.65 | +5.69, +4.98, +6.29 | +4.56 to +6.80 | +1.35 | +1.42, +0.67, +1.96 | +0.37 to +2.49 |
| Student minus the 9B only prompted | 0.8b-A minus Qwen3.5-9B | +1.72 | +0.73, +4.23, +0.19 | -2.02 to +3.13 | -2.65 | -3.65, -0.12, -4.19 | -6.32 to -1.26 |
| Student minus the 9B only prompted | 270m-A minus Qwen3.5-9B | -7.24 | -7.48, -7.25, -6.98 | -11.19 to -4.20 | -11.51 | -11.79, -11.48, -11.25 | -15.40 to -8.55 |

## Comparisons on familiar products (`val_b`), all four kinds of command, points

|  | Comparison | Strict | Per seed | 95% by product, seed 42 | Lenient | Per seed | 95% by product, seed 42 |
|---|---|---|---|---|---|---|---|
| H1 | 2b-B minus 2b-A | -0.25 | -0.34, -0.17, -0.25 | -0.64 to -0.08 | -0.21 | -0.29, -0.08, -0.25 | -0.59 to -0.04 |
| H1 | 0.8b-B minus 0.8b-A | -0.28 | -0.25, -0.34, -0.25 | -0.58 to +0.08 | -0.20 | -0.13, -0.29, -0.17 | -0.44 to +0.20 |
| H4 | 2b-A minus 2b-lora | -0.60 | -0.38, -0.84, -0.59 | -0.65 to -0.12 | -0.57 | -0.38, -0.80, -0.55 | -0.65 to -0.12 |
| H4 | 0.8b-A minus 0.8b-lora | -0.32 | -0.29, -0.29, -0.38 | -0.64 to -0.04 | -0.29 | -0.29, -0.29, -0.29 | -0.64 to -0.04 |
| H4 | 270m-A minus 270m-lora | -1.13 | -1.05, -1.09, -1.26 | -1.54 to -0.57 | -1.05 | -0.92, -1.01, -1.22 | -1.41 to -0.45 |
| H5 | 2b-D minus 2b-C | +1.33 | +1.22, +1.01, +1.76 | +0.20 to +2.24 | -1.09 | -1.17, -1.30, -0.80 | -2.07 to -0.29 |
| H5 | 0.8b-D minus 0.8b-C | +1.15 | +1.13, +1.30, +1.01 | +0.12 to +2.14 | -1.10 | -1.22, -1.05, -1.05 | -2.07 to -0.36 |
| H5 | 270m-D minus 270m-C | +0.48 | +0.29, +0.42, +0.71 | -0.64 to +1.22 | -1.59 | -1.80, -1.64, -1.34 | -2.76 to -0.87 |
| H3 | teacher-9b-lora-lr2e-5-IQ2_M minus 2b-A | +0.62 | +0.50, +0.76, +0.59 | +0.16 to +0.89 | +0.60 | +0.50, +0.71, +0.59 | +0.21 to +0.85 |
| H3 | 2b-A-Q4_K_M minus 0.8b-A | -0.35 | -0.17, -0.59, -0.29 | -0.56 to +0.27 | -0.32 | -0.08, -0.55, -0.34 | -0.50 to +0.37 |
| H3 | 0.8b-A-Q4_K_M minus 270m-A | +2.94 | +2.81, +2.94, +3.06 | +2.10 to +3.51 | +2.80 | +2.64, +2.73, +3.02 | +1.93 to +3.35 |
| No labels: 9B's answers minus labels | 2b-C minus 2b-A | -9.65 | -9.90, -9.31, -9.73 | -11.19 to -8.64 | -5.61 | -5.96, -5.37, -5.49 | -7.10 to -4.84 |
| No labels: 9B's answers minus labels | 0.8b-C minus 0.8b-A | -9.77 | -9.94, -10.03, -9.35 | -11.16 to -8.75 | -5.82 | -5.87, -6.00, -5.58 | -6.99 to -4.77 |
| No labels: 9B's answers minus labels | 270m-C minus 270m-A | -7.69 | -7.84, -7.72, -7.51 | -9.06 to -6.71 | -3.69 | -3.73, -3.78, -3.57 | -4.97 to -2.53 |
| Student minus the fine-tuned 9B | 2b-A minus teacher-9b-lora-lr2e-5 | -0.81 | -0.67, -0.96, -0.80 | -1.03 to -0.36 | -0.73 | -0.59, -0.88, -0.71 | -0.92 to -0.29 |
| Student minus the fine-tuned 9B | 0.8b-A minus teacher-9b-lora-lr2e-5 | -0.49 | -0.55, -0.34, -0.59 | -0.95 to -0.22 | -0.46 | -0.55, -0.34, -0.50 | -0.95 to -0.22 |
| Student minus the fine-tuned 9B | 270m-A minus teacher-9b-lora-lr2e-5 | -3.43 | -3.31, -3.36, -3.61 | -4.01 to -2.65 | -3.24 | -3.15, -3.15, -3.44 | -3.83 to -2.48 |
| Student minus the 9B only prompted | 2b-A minus Qwen3.5-9B | +9.65 | +9.77, +9.48, +9.69 | +8.51 to +11.07 | +6.17 | +6.29, +6.00, +6.21 | +5.16 to +7.49 |
| Student minus the 9B only prompted | 0.8b-A minus Qwen3.5-9B | +9.97 | +9.90, +10.11, +9.90 | +8.70 to +11.15 | +6.43 | +6.33, +6.54, +6.42 | +5.18 to +7.56 |
| Student minus the 9B only prompted | 270m-A minus Qwen3.5-9B | +7.03 | +7.13, +7.09, +6.88 | +5.91 to +8.40 | +3.65 | +3.73, +3.73, +3.48 | +2.49 to +5.02 |
