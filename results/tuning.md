# Tuning runs

Tuning only, not a result: one seed (42), scored on 25 training products (955 commands, 3,820 inputs) that these runs
never saw. The test sets were not opened. EMR in percent; Tier 1 = misspelled commands.

## Every run

| Run | Target | Learning rate | Smoothing / weight decay | Epoch kept | EMR | Tier 1 |
|---|---|---|---|---|---|---|
| tune-0.8b-A-1epoch | A | 1e-06 | 0 / 0.1 | 1 of 1 | 97.67 | 91.20 |
| tune-0.8b-A-lr1e-4 | A | 0.0001 | 0 / 0.01 | 1 of 3 | 0.00 | 0.00 |
| tune-0.8b-A-lr1e-5 | A | 1e-05 | 0 / 0.01 | 3 of 3 | 66.10 | 57.49 |
| tune-0.8b-A-lr1e-6 | A | 1e-06 | 0 / 0.01 | 1 of 3 | 97.72 | 91.20 |
| tune-0.8b-A-lr3e-5 | A | 3e-05 | 0 / 0.01 | 3 of 3 | 49.53 | 39.16 |
| tune-0.8b-A-lr3e-6 | A | 3e-06 | 0 / 0.01 | 1 of 3 | 90.31 | 84.40 |
| tune-0.8b-A-lr3e-7 | A | 3e-07 | 0 / 0.01 | 1 of 3 | 98.14 | 92.57 |
| tune-0.8b-A-sm0.0-wd0.1 | A | 1e-06 | 0 / 0.1 | 1 of 3 | 98.17 | 92.98 |
| tune-0.8b-A-sm0.1-wd0.01 | A | 1e-06 | 0.1 / 0.01 | 1 of 3 | 83.51 | 75.18 |
| tune-0.8b-A-sm0.1-wd0.1 | A | 1e-06 | 0.1 / 0.1 | 1 of 3 | 87.25 | 76.65 |
| tune-0.8b-B-T1-mix0.5 | B, T 1, mix 0.5 | 1e-06 | 0 / 0.1 | 1 of 1 | 96.23 | 90.58 |
| tune-0.8b-B-T1-mix0.9 | B, T 1, mix 0.9 | 1e-06 | 0 / 0.1 | 1 of 1 | 97.80 | 91.31 |
| tune-0.8b-B-T2-mix0.5 | B, T 2, mix 0.5 | 1e-06 | 0 / 0.1 | 1 of 1 | 97.38 | 90.26 |
| tune-0.8b-B-T2-mix0.9 | B, T 2, mix 0.9 | 1e-06 | 0 / 0.1 | 1 of 1 | 97.07 | 90.26 |
| tune-270m-A-1epoch-lr1e-5 | A | 1e-05 | 0 / 0.1 | 1 of 1 | 80.86 | 70.26 |
| tune-270m-A-1epoch-lr1e-6 | A | 1e-06 | 0 / 0.1 | 1 of 1 | 95.18 | 81.26 |
| tune-270m-A-1epoch-lr3e-6 | A | 3e-06 | 0 / 0.1 | 1 of 1 | 89.61 | 79.37 |
| tune-270m-A-1epoch-lr3e-7 | A | 3e-07 | 0 / 0.1 | 1 of 1 | 93.69 | 75.29 |
| tune-2b-A-1epoch-lr1e-6 | A | 1e-06 | 0 / 0.1 | 1 of 1 | 93.85 | 89.53 |
| tune-2b-A-1epoch-lr1e-7 | A | 1e-07 | 0 / 0.1 | 1 of 1 | 97.67 | 90.68 |
| tune-2b-A-1epoch-lr3e-6 | A | 3e-06 | 0 / 0.1 | 1 of 1 | 97.57 | 90.26 |
| tune-2b-A-1epoch-lr3e-7 | A | 3e-07 | 0 / 0.1 | 1 of 1 | 98.80 | 95.18 |
| tune-half-teacher-1 | A | 2e-05 | 0 / 0.01 | 1 of 1 | 99.19 | 96.75 |
| tune-half-teacher-2 | A | 2e-05 | 0 / 0.01 | 1 of 1 | 99.08 | 96.34 |
| tune-teacher-9b-lora-lr2e-5 | A | 2e-05 | 0 / 0.01 | 3 of 3 | 99.53 | 98.12 |
| tune-teacher-9b-lora-lr6e-5 | A | 6e-05 | 0 / 0.01 | 2 of 3 | 99.35 | 97.38 |
| tune-teacher-9b-lora-s42 | A | 0.0002 | 0 / 0.01 | 3 of 3 | 93.59 | 88.59 |

Three first trial runs were scored on validation half A before the tuning set was changed. That set is
saturated (all its products are in training), so they are not listed or included.

## Does the teacher help the 0.8B? (one seed)

Target A is `tune-0.8b-A-1epoch`. Target B uses two half teachers (113 and 112 products), each labelling the products it
never saw. Intervals resample the 25 products.

| Run | EMR minus A | 95% interval | Tier 1 minus A | 95% interval |
|---|---|---|---|---|
| T 1, mix 0.5 | -1.44 | -4.90 to 0.43 | -0.63 | -3.80 to 1.73 |
| **T 1, mix 0.9** | +0.13 | -0.41 to 0.77 | +0.10 | -1.80 to 2.27 |
| T 2, mix 0.5 | -0.29 | -1.23 to 0.63 | -0.94 | -3.65 to 1.77 |
| T 2, mix 0.9 | -0.60 | -2.31 to 0.74 | -0.94 | -4.08 to 2.06 |
| 9B teacher itself | +1.86 | 1.15 to 2.68 | +6.91 | 4.46 to 9.55 |

- No setting shows a gain. The best one is chosen from four, so even its +0.13 is slightly flattering.
- The -1.44 is mostly one product: "duffel bag" has 73 of that run's 144 errors.
- Too little doubt is not the whole explanation: the half teachers doubt (over 1%) 15.7% of misspelled inputs and about
  2% of the others. The full teacher: 0.3% and 0%.

## LoRA students: learning rate (2026-12-26)

One epoch, weight decay 0.01, target A, seed 42, same 25 unseen products. The full fine-tuning run is the chosen
one-epoch run of the same student. 2B and 270M were best at the lowest planned rate, so 6e-6 was added once for them.

| Run | Learning rate | EMR | Tier 1 |
|---|---|---|---|
| tune-2b-lora-lr6e-6 | 6e-6 | 98.72 | 94.87 |
| tune-2b-lora-lr2e-5 | **2e-5** | **98.98** | 95.92 |
| tune-2b-lora-lr6e-5 | 6e-5 | 94.11 | 90.37 |
| tune-2b-lora-lr2e-4 | 2e-4 | 93.22 | 87.02 |
| tune-0.8b-lora-lr2e-5 | 2e-5 | 97.64 | 90.89 |
| tune-0.8b-lora-lr6e-5 | **6e-5** | **98.17** | 92.88 |
| tune-0.8b-lora-lr2e-4 | 2e-4 | 88.69 | 81.68 |
| tune-270m-lora-lr6e-6 | 6e-6 | 94.61 | 78.43 |
| tune-270m-lora-lr2e-5 | **2e-5** | **95.97** | 84.19 |
| tune-270m-lora-lr6e-5 | 6e-5 | 91.73 | 81.68 |
| tune-270m-lora-lr2e-4 | 2e-4 | 87.09 | 76.13 |

Full fine-tuning for comparison: 2B 98.80, 0.8B 97.67, 270M 95.18. One seed, so no conclusion about LoRA yet.

## Chosen settings

See `configs/frozen.json`. Target B uses five teachers instead of two halves (see `docs/rules.md`).
