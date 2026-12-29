# Tables of the paper

Made by `src/paper_tables.py` from the saved answers. EMR: exact match rate in %. Lenient: a misspelled product name copied whole from a misspelled command also counts. Main test: new products. Fine-tuned models: trained on labels, mean and range of seeds 42 to 44. The figures of the paper are drawn by `src/paper_figures.py`.

## Results of the 16-bit models on the main test

| Model | All | Range | Clean | Misspelled | Conversational | Self-correcting | Lenient, all |
|---|---|---|---|---|---|---|---|
| Qwen3.5 9B, fine-tuned | 96.6 | 95.8 to 97.0 | 97.0 | 93.4 | 97.9 | 98.1 | 96.6 |
| Qwen3.5 2B, fine-tuned | 94.0 | 93.4 to 94.7 | 95.5 | 86.9 | 98.5 | 95.3 | 94.2 |
| Qwen3.5 0.8B, fine-tuned | 90.1 | 88.6 to 92.6 | 94.6 | 80.2 | 92.8 | 92.8 | 90.2 |
| Gemma 3 270M, fine-tuned | 81.2 | 80.9 to 81.4 | 88.0 | 65.2 | 87.6 | 83.9 | 81.3 |
| Qwen4 35B, prompted | 92.1 | - | 97.8 | 82.5 | 95.8 | 92.2 | 93.8 |
| Qwen3.5 9B, prompted | 88.4 | - | 96.5 | 70.9 | 96.1 | 90.1 | 92.8 |
| Qwen3.5 2B, prompted | 80.4 | - | 91.3 | 62.8 | 91.4 | 76.2 | 84.1 |
| Qwen3.5 0.8B, prompted | 68.4 | - | 82.4 | 57.5 | 76.2 | 57.5 | 71.6 |
| Gemma 3 270M, prompted | 8.5 | - | 10.0 | 6.2 | 13.1 | 4.7 | 8.6 |

## Planned comparisons on the main test

|  | Comparison | Difference | 95% over seeds | Corrected p | First rule met | Final rule met |
|---|---|---|---|---|---|---|
| H1 | 2B: teachers added to labels | +0.31 | -1.45 to +2.06 | 0.1680 | no | no |
| H1 | 0.8B: teachers added to labels | +2.04 | +0.34 to +3.74 | 0.0008 | yes | no |
| H4 | 2B: full training instead of LoRA | -1.35 | -7.36 to +4.66 | 0.0012 | no | no |
| H4 | 0.8B: full training instead of LoRA | +0.85 | -4.38 to +6.07 | 0.5435 | no | no |
| H4 | 270M: full training instead of LoRA | +2.81 | +0.68 to +4.93 | 0.5435 | no | no |
| H5 | 2B: Qwen4's answers instead of the 9B's | +1.33 | -0.41 to +3.07 | 0.5435 | no | no |
| H5 | 0.8B: Qwen4's answers instead of the 9B's | +1.37 | -0.56 to +3.29 | 0.1680 | no | no |
| H5 | 270M: Qwen4's answers instead of the 9B's | +1.44 | -2.45 to +5.34 | 0.0008 | yes | no |
| H3 | 9B at IQ2_M instead of 16-bit 2B | -1.22 | -2.71 to +0.28 | 0.0893 | - | no |
| H3 | 2B at Q4_K_M instead of 16-bit 0.8B | +4.11 | +2.52 to +5.69 | 0.0003 | - | yes |
| H3 | 0.8B at Q4_K_M instead of 16-bit 270M | +9.20 | +4.15 to +14.26 | 0.0003 | - | yes |
| List | 2B: with minus without the product list, misspelled commands | +6.75 | +6.00 to +7.50 | 0.0003 | - | yes |
| List | 0.8B: with minus without the product list, misspelled commands | +11.43 | +10.68 to +12.17 | 0.0003 | - | yes |
| List | 270M: with minus without the product list, misspelled commands | +20.31 | +19.33 to +21.28 | 0.0003 | - | yes |

## File size, time and EMR of all formats

| Model | Format | Size (MB) | Time (s) | EMR | Range | EMR with teachers |
|---|---|---|---|---|---|---|
| Qwen3.5 9B | 16-bit | 17921 | 4.59 | 96.6 | 95.8 to 97.0 | - |
| Qwen3.5 9B | Q8_0 | 9528 | 3.38 | 96.5 | 95.7 to 97.0 | - |
| Qwen3.5 9B | Q4_K_M | 5681 | 2.43 | 97.2 | 96.5 to 97.6 | - |
| Qwen3.5 9B | IQ3_XXS | 4011 | 3.39 | 96.4 | 95.7 to 97.2 | - |
| Qwen3.5 9B | IQ2_M | 3705 | 2.97 | 92.8 | 92.7 to 93.0 | - |
| Qwen3.5 2B | 16-bit | 3776 | 1.14 | 94.0 | 93.4 to 94.7 | 94.4 |
| Qwen3.5 2B | Q8_0 | 2012 | 0.83 | 93.9 | 92.8 to 94.6 | 94.4 |
| Qwen3.5 2B | Q4_K_M | 1285 | 0.63 | 94.8 | 94.6 to 95.0 | 94.5 |
| Qwen3.5 2B | IQ3_XXS | 941 | 0.80 | 90.0 | 89.4 to 90.9 | 90.1 |
| Qwen3.5 0.8B | 16-bit | 1517 | 0.54 | 90.1 | 88.6 to 92.6 | 93.0 |
| Qwen3.5 0.8B | Q8_0 | 812 | 0.42 | 90.1 | 88.6 to 92.6 | 93.0 |
| Qwen3.5 0.8B | Q4_K_M | 535 | 0.35 | 90.4 | 89.0 to 92.8 | 92.5 |
| Qwen3.5 0.8B | IQ3_XXS | 405 | 0.40 | 84.7 | 82.5 to 87.2 | 87.4 |
| Gemma 3 270M | 16-bit | 543 | 0.19 | 81.2 | 80.9 to 81.4 | - |
| Gemma 3 270M | Q8_0 | 292 | 0.15 | 80.6 | 80.3 to 81.0 | - |
| Gemma 3 270M | Q4_K_M | 253 | 0.15 | 75.9 | 74.7 to 76.9 | - |
| Gemma 3 270M | IQ3_XXS | 236 | 0.15 | 59.7 | 57.4 to 61.9 | - |

## Wrong fields on the main test, in % of all answers

| Model | Wrong action | Wrong quantity | Wrong product | No valid JSON |
|---|---|---|---|---|
| Qwen3.5 9B, fine-tuned | 1.88 | 0.29 | 1.40 | 0.00 |
| Qwen3.5 2B, fine-tuned | 3.22 | 0.69 | 2.31 | 0.00 |
| Qwen3.5 0.8B, fine-tuned | 4.27 | 1.04 | 5.13 | 0.00 |
| Gemma 3 270M, fine-tuned | 6.86 | 2.31 | 11.27 | 0.00 |
| Qwen3.5 9B, prompted | 4.79 | 2.21 | 6.31 | 0.02 |

## Smallest file at most 5 points below the fine-tuned 16-bit Qwen3.5 9B

| Commands | Without list, trained on labels only | Without list, all models | With product list |
|---|---|---|---|
| All | Qwen3.5 2B, Q4_K_M, 1285 MB (-1.83) | Qwen3.5 0.8B with teachers, Q4_K_M, 535 MB (-4.06) | Qwen3.5 0.8B, IQ3_XXS, 405 MB (-4.81) |
| Clean | Qwen3.5 0.8B, Q4_K_M, 535 MB (-1.89) | Qwen3.5 0.8B with teachers, IQ3_XXS, 405 MB (-4.06) | Gemma 3 270M, Q8_0, 292 MB (-3.19) |
| Misspelled | Qwen3.5 9B, IQ3_XXS, 4011 MB (-1.22) | Qwen3.5 9B, IQ3_XXS, 4011 MB (-1.22) | Qwen3.5 0.8B, IQ3_XXS, 405 MB (-4.92) |
| Conversational | Qwen3.5 0.8B, Q4_K_M, 535 MB (-4.64) | Qwen3.5 0.8B with teachers, IQ3_XXS, 405 MB (-4.83) | Gemma 3 270M, Q8_0, 292 MB (-4.69) |
| Self-correcting | Qwen3.5 2B, Q4_K_M, 1285 MB (-2.58) | Qwen3.5 0.8B with teachers, Q4_K_M, 535 MB (-4.06) | Qwen3.5 0.8B, Q4_K_M, 535 MB (-4.11) |

## Text: the dataset

|  | Training | Main test |
|---|---|---|
| Commands | 9600 | 1200 |
| Products | 250 | 176 |
| Sentence templates of the clean commands | 31 | 269 |
| Templates that are in both | 0 | 0 |
| Misspelled commands with a misspelled product name | 2319 | 325 |

## Text: EMR on misspelled commands

| Model, trained on labels | Name intact (875 commands) | Name misspelled (325 commands) |
|---|---|---|
| Qwen3.5 9B | 96.4 | 85.4 |
| Qwen3.5 2B | 94.6 | 66.1 |
| Qwen3.5 0.8B | 90.1 | 53.4 |
| Gemma 3 270M | 78.9 | 28.3 |

## Text: wrong actions

| Model, trained on labels | Wrong action, first word not in the training data (687 commands) | Wrong action, other commands (513) | Wrong actions, three seeds | Add read as remove (seeds 42, 43, 44) |
|---|---|---|---|---|
| Qwen3.5 2B | 4.11 | 2.01 | 463 | 197 (40, 73, 84) |
| Qwen3.5 0.8B | 4.84 | 3.51 | 615 | 514 (218, 6, 290) |
