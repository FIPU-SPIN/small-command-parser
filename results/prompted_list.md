# Prompted models with the product list

Made by `src/prompted_list.py` from saved answers. Main test, 16-bit unless stated otherwise, right answers in %. Fine-tuned models: mean of seeds 42 to 44.

| Model | All, without list | All, with list | Misspelled, without list | Misspelled, with list |
|---|---|---|---|---|
| 9B, fine-tuned | 96.60 | 97.72 | 93.44 | 96.44 |
| 2B, fine-tuned | 94.05 | 95.89 | 86.89 | 93.64 |
| 0.8B, fine-tuned | 90.11 | 94.57 | 80.19 | 91.69 |
| 270M, fine-tuned | 81.16 | 90.85 | 65.19 | 85.50 |
| Qwen4 35B (Q4_K_M), prompted | 92.08 | 94.31 | 82.50 | 91.33 |
| 9B, prompted | 88.40 | 93.10 | 70.92 | 89.58 |
| 2B, prompted | 80.44 | 84.81 | 62.75 | 79.67 |
| 0.8B, prompted | 68.40 | 72.94 | 57.50 | 74.33 |
| 270M, prompted | 8.48 | 10.25 | 6.17 | 8.08 |
