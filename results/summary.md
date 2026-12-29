# Results: how small can a shopping-command parser get, and does a teacher help?

The task: turn a shopping command into JSON, for example `grb fourteen bf brskt pls` into `{"action": "add", "product": "beef brisket", "quantity": 14}`.
All runs were made from 25 to 29 December 2026. The tables and figures are made by `src/summary.py` from the scored answers; the text is in `docs/summary_text.md`.

## In short

1. **A small trained model beats a large one only if the large one was not trained.** The 2B student is 5.7 points better on new products than the same-family 9B that
   was only prompted, but only 1.35 points if a misspelling copied from the command counts as right (section 2). Against the 9B trained on the same data, every student is lower on average.
2. **The parser can shrink from 17,921 MB to 1,285 MB for 1.8 points.** That is the 2B at Q4_K_M. A 535 MB file (0.8B with teachers) also stays within our 5-point
   limit, 4.1 points below, but only just, and it depends on a gain from the teachers that is not confirmed.
3. **Learning from teachers is not shown to help.** The 0.8B gained 2.9 points in the first three seeds, but five new seeds did not confirm it. The 2B did not gain.
4. **Q4_K_M is the format to use** for the 9B, 2B and 0.8B: about a third of the size, no loss we can detect, and the fastest on the CPU we used.
5. **Misspelled names of new products are the weak spot of the models.** On its own, no student comes within 5 points of the trained 9B there, at any size. More and other
   misspelled training text did not help the 0.8B.
6. **A list of the shop's products closes most of that gap.** With it the 0.8B rises from 80.2 to 91.7 on misspelled commands and from 90.1 to 94.6 on all of them. The program
   can also notice 95.3% of products that are not on the list, but it asks too often on kinds of typos this dataset does not have. The list is extra information, so
   sections 1 to 4 do not use it.

## What was compared

- **Models:** Qwen3.5 9B (teacher), Qwen3.5 2B, Qwen3.5 0.8B and Gemma 3 270M (students). Qwen4 35B, only prompted and at 4-bit, is a second teacher.
- **What the students learn from:** the correct labels; labels plus the probabilities of five trained 9B teachers; or only the answers of a teacher that was prompted.
- **Data:** a synthetic dataset in English. 9,600 training commands about 250 products, each in four versions: clean, misspelled, conversational and self-correcting. **New products:** 1,200 commands about
  176 products that are not in the training commands, also with new sentence templates, so both differ from training. **Familiar products:** 596 commands about products from training.
- **Score:** share of answers in which action, product and quantity are all right. Everything runs in llama.cpp. Three seeds per model.
- **Limits fixed in advance:** at most 2 points below the trained 9B "matches", more than 5 points below "breaks".

## 1. Accuracy of the 16-bit models

| Model | New products (range over seeds) | Clean | Misspelled | Conversational | Self-correcting | Familiar products |
|---|---|---|---|---|---|---|
| 9B, fine-tuned (LoRA) | 96.6 (95.8 to 97.0) | 97.0 | 93.4 | 97.9 | 98.1 | 99.9 |
| 2B, labels | 94.0 (93.4 to 94.7) | 95.5 | 86.9 | 98.5 | 95.3 | 99.1 |
| 2B, labels and teachers | 94.4 (94.2 to 94.7) | 96.3 | 87.3 | 98.1 | 95.7 | 98.8 |
| 2B, labels, LoRA | 95.4 (93.5 to 97.0) | 96.9 | 88.3 | 98.7 | 97.6 | 99.7 |
| 2B, 9B's answers | 89.5 (89.4 to 89.8) | 98.4 | 71.0 | 96.9 | 91.9 | 89.4 |
| 2B, Qwen4's answers | 90.9 (90.3 to 91.2) | 96.9 | 80.0 | 95.2 | 91.5 | 90.8 |
| 0.8B, labels | 90.1 (88.6 to 92.6) | 94.6 | 80.2 | 92.8 | 92.8 | 99.4 |
| 0.8B, labels and teachers | 93.0 (92.7 to 93.4) | 97.1 | 83.4 | 96.4 | 95.0 | 99.1 |
| 0.8B, labels, LoRA | 89.3 (88.3 to 89.8) | 93.6 | 79.4 | 91.8 | 92.4 | 99.7 |
| 0.8B, 9B's answers | 88.4 (87.9 to 88.8) | 97.4 | 66.6 | 96.0 | 93.5 | 89.6 |
| 0.8B, Qwen4's answers | 89.7 (89.2 to 90.1) | 96.6 | 75.0 | 94.9 | 92.3 | 90.8 |
| 270M, labels | 81.2 (80.9 to 81.4) | 88.0 | 65.2 | 87.6 | 83.9 | 96.5 |
| 270M, labels, LoRA | 78.4 (77.5 to 79.0) | 83.5 | 62.9 | 83.7 | 83.4 | 97.6 |
| 270M, 9B's answers | 76.5 (75.2 to 77.3) | 85.1 | 57.1 | 81.9 | 81.9 | 88.8 |
| 270M, Qwen4's answers | 77.9 (77.1 to 78.5) | 85.8 | 60.9 | 83.1 | 81.9 | 89.2 |
| Qwen4 35B (4-bit), only prompted | 92.1 | 97.8 | 82.5 | 95.8 | 92.2 | 90.4 |
| 9B, only prompted | 88.4 | 96.5 | 70.9 | 96.1 | 90.1 | 89.4 |
| 2B, only prompted | 80.4 | 91.3 | 62.8 | 91.4 | 76.2 | 78.1 |
| 0.8B, only prompted | 68.4 | 82.4 | 57.5 | 76.2 | 57.5 | 69.4 |
| 270M, only prompted | 8.5 | 10.0 | 6.2 | 13.1 | 4.7 | 14.3 |

"Labels" and "answers" say what the student learned from. "LoRA" trains a small add-on, all other students are trained in full. Prompted models get a longer prompt with examples.

**Against the 9B that was only prompted.** Trained on labels, all three students are far better on familiar products. On new products the 2B is better, the 0.8B is not
clearly better, and the 270M is worse. This was not a planned comparison, so it is described and not tested.

| Products | Student | Mean | Per seed | 95% by product, seed 42 |
|---|---|---|---|---|
| New | 2B | +5.7 | +5.7, +5.0, +6.3 | +4.6 to +6.8 |
| New | 0.8B | +1.7 | +0.7, +4.2, +0.2 | -2.0 to +3.1 |
| New | 270M | -7.2 | -7.5, -7.3, -7.0 | -11.2 to -4.2 |
| Familiar | 2B | +9.6 | +9.8, +9.5, +9.7 | +8.5 to +11.1 |
| Familiar | 0.8B | +10.0 | +9.9, +10.1, +9.9 | +8.7 to +11.1 |
| Familiar | 270M | +7.0 | +7.1, +7.1, +6.9 | +5.9 to +8.4 |

**Against the trained 9B.** On familiar products the 2B and 0.8B match it (0.8 and 0.5 points lower on average); the 270M is 3.4 lower. On new products they are 2.6, 6.5 and
15.4 points lower. By the fixed limits the 2B lies between "matches" and "breaks", and the 0.8B and 270M break (for the 0.8B, seed 43 alone would not).
The gap is largest on misspelled commands: 6.6, 13.2 and 28.2 points.

![Familiar against new products](new_familiar.png)

## 2. Which planned comparisons hold

Eleven comparisons on new products were planned. Eight (H1, H4, H5) were fixed before any test score existed. The three size pairs (H3) were fixed before the
compressed files were scored, when the 16-bit scores were already known; they follow from file size alone. "Holds" means all of these: significant for seed 42 after correction, the same direction in the first
three seeds, and a 95% interval over seeds that excludes zero.

![Planned comparisons](planned.png)

|  | Comparison (first minus second) | Mean | 95% over seeds | p, seed 42 (Holm) | Per seed | Outcome |
|---|---|---|---|---|---|---|
| H1 | 2B: teachers added to labels | +0.31 | -1.45 to +2.06 | 0.1680 | +0.60, +0.81, -0.50 | sign changes |
| H1 | 0.8B: teachers added to labels | +2.04 | +0.34 to +3.74 | 0.0008 | +4.31, +0.25, +4.08, -1.12, +3.40, +3.48, +1.21, +0.73 | not confirmed by new seeds |
| H4 | 2B: full training instead of LoRA | -1.35 | -7.36 to +4.66 | 0.0012 | -1.65, -3.60, +1.21 | sign changes |
| H4 | 0.8B: full training instead of LoRA | +0.85 | -4.38 to +6.07 | 0.5435 | +0.83, +2.96, -1.25 | sign changes |
| H4 | 270M: full training instead of LoRA | +2.81 | +0.68 to +4.93 | 0.5435 | +1.92, +3.62, +2.88 | not confirmed |
| H5 | 2B: Qwen4's answers instead of the 9B's | +1.33 | -0.41 to +3.07 | 0.5435 | +0.54, +1.87, +1.58 | not confirmed |
| H5 | 0.8B: Qwen4's answers instead of the 9B's | +1.37 | -0.56 to +3.29 | 0.1680 | +0.79, +2.25, +1.06 | not confirmed |
| H5 | 270M: Qwen4's answers instead of the 9B's | +1.44 | -2.45 to +5.34 | 0.0008 | +3.21, +0.21, +0.92 | first rule only |
| H3 | 9B at IQ2_M instead of 16-bit 2B | -1.22 | -2.71 to +0.28 | 0.0893 | -1.33, -0.67, -1.65 | not confirmed |
| H3 | 2B at Q4_K_M instead of 16-bit 0.8B | +4.11 | +2.52 to +5.69 | 0.0003 | +5.85, +2.17, +5.98 | holds |
| H3 | 0.8B at Q4_K_M instead of 16-bit 270M | +9.20 | +4.15 to +14.26 | 0.0003 | +8.42, +11.60, +7.58 | holds |

- **The interval over seeds came later for H1, H4 and H5.** Their first rule had only the first two conditions; the third was added on 28 December, before the H3 scores.
  Under the first rule two of the eight are claimed: teachers for the 0.8B (H1) and Qwen4's answers for the 270M (H5, "first rule only"). Neither passes the stricter check.
- **H1 for the 0.8B** was repeated with five new seeds, which had to confirm it on their own. They gave +1.54 (-0.87 to +3.95). All eight seeds together give +2.04, and that interval
  excludes zero, but three of the eight had been seen before.

| Hypothesis | Answer |
|---|---|
| H1: labels plus teachers beat labels only | **Not confirmed** for the 0.8B, not shown for the 2B |
| H2: students match the trained 9B on familiar but not on new products, with the largest gap on misspelled commands | **Supported** for the 2B and 0.8B. The 270M does not match it on either |
| H3: at the same file size a compressed larger model beats a smaller 16-bit model | **Not as a general rule.** True for 2B against 0.8B and 0.8B against 270M; not for the 9B, which needs a 2-bit format to be that small |
| H4: full training beats LoRA | **Not shown** for any student |
| H5: a newer teacher gives better students when there are no labels | **Not confirmed.** All nine runs point that way, by about 1.4 points, but only because copied misspellings count as wrong |

**Without labels** students lose accuracy: learning from the prompted 9B's answers costs the 2B 4.5 and the 270M 4.7 points on average. For the 0.8B it is 1.8, and the sign changes
between seeds. The loss is on misspelled commands, because the prompted 9B copies the misspelling and the students learn that.

**What depends on the spelling rule.** A product name must be spelled correctly, but the prompt never asks a model to correct spelling. A lenient score accepts a damaged name that is copied whole
from a misspelled command, if action and quantity are right. It was made after the strict scores were seen, so it decides no hypothesis:

| Comparison, new products | Strict score | Lenient score |
|---|---|---|
| 2B: Qwen4's answers instead of the 9B's | +1.33 | -1.52 |
| 0.8B: Qwen4's answers instead of the 9B's | +1.37 | -1.35 |
| 270M: Qwen4's answers instead of the 9B's | +1.44 | -0.41 |
| 2B: 9B's answers minus labels | -4.51 | -0.04 |
| 0.8B: 9B's answers minus labels | -1.76 | +2.96 |
| 270M: 9B's answers minus labels | -4.68 | -1.00 |
| 2B: trained on labels, minus the 9B only prompted | +5.65 | +1.35 |
| 0.8B: trained on labels, minus the 9B only prompted | +1.72 | -2.65 |
| 270M: trained on labels, minus the 9B only prompted | -7.24 | -11.51 |

- **Qwen4 is not the better teacher under the lenient score.** Its students are ahead only because it corrects spelling more often than the prompted 9B does.
- **The loss without labels on new products comes mostly from copying.** On familiar products labels stay 3.7 to 5.8 points better.
- **Models trained on labels change by at most 0.2 points,** so H1, H3, H4 and the distance to the trained 9B stay as they are.

## 3. File size

![Accuracy against file size](size_accuracy.png)

| Model | Format | MB | New products (range over seeds) | Against the 16-bit 9B | Seconds per answer |
|---|---|---|---|---|---|
| 9B | 16-bit | 17,921 | 96.6 (95.8 to 97.0) | +0.0 | 4.59 |
| 9B | Q8_0 | 9,528 | 96.5 (95.7 to 97.0) | -0.1 | 3.38 |
| 9B | Q4_K_M | 5,681 | 97.2 (96.5 to 97.6) | +0.6 | 2.43 |
| 9B | IQ3_XXS | 4,011 | 96.4 (95.7 to 97.2) | -0.2 | 3.39 |
| 9B | IQ2_M | 3,705 | 92.8 (92.7 to 93.0) | -3.8 | 2.97 |
| 2B | 16-bit | 3,776 | 94.0 (93.4 to 94.7) | -2.6 | 1.14 |
| 2B | Q8_0 | 2,012 | 93.9 (92.8 to 94.6) | -2.7 | 0.83 |
| 2B | Q4_K_M | 1,285 | 94.8 (94.6 to 95.0) | -1.8 | 0.63 |
| 2B | IQ3_XXS | 941 | 90.0 (89.4 to 90.9) | -6.6 | 0.80 |
| 2B with teachers | 16-bit | 3,776 | 94.4 (94.2 to 94.7) | -2.2 | not timed |
| 2B with teachers | Q8_0 | 2,012 | 94.4 (94.2 to 94.7) | -2.2 | not timed |
| 2B with teachers | Q4_K_M | 1,285 | 94.5 (93.9 to 95.0) | -2.1 | not timed |
| 2B with teachers | IQ3_XXS | 941 | 90.1 (89.2 to 91.4) | -6.5 | not timed |
| 0.8B | 16-bit | 1,517 | 90.1 (88.6 to 92.6) | -6.5 | 0.54 |
| 0.8B | Q8_0 | 812 | 90.1 (88.6 to 92.6) | -6.5 | 0.42 |
| 0.8B | Q4_K_M | 535 | 90.4 (89.0 to 92.8) | -6.2 | 0.35 |
| 0.8B | IQ3_XXS | 405 | 84.7 (82.5 to 87.2) | -11.9 | 0.40 |
| 0.8B with teachers | 16-bit | 1,517 | 93.0 (92.7 to 93.4) | -3.6 | not timed |
| 0.8B with teachers | Q8_0 | 812 | 93.0 (92.8 to 93.2) | -3.6 | not timed |
| 0.8B with teachers | Q4_K_M | 535 | 92.5 (92.1 to 92.8) | -4.1 | not timed |
| 0.8B with teachers | IQ3_XXS | 405 | 87.4 (86.4 to 88.6) | -9.2 | not timed |
| 270M | 16-bit | 543 | 81.2 (80.9 to 81.4) | -15.4 | 0.19 |
| 270M | Q8_0 | 292 | 80.6 (80.3 to 81.0) | -16.0 | 0.15 |
| 270M | Q4_K_M | 253 | 75.9 (74.7 to 76.9) | -20.7 | 0.15 |
| 270M | IQ3_XXS | 236 | 59.7 (57.4 to 61.9) | -36.9 | 0.15 |

Seconds: median per answer, 8 threads, seed 42, see section 4. The students with teachers have the same structure and size as those without, but were not timed.

**Smallest file at most 5 points below the trained 16-bit 9B, mean of three seeds:**

| Commands | Smallest file | MB | Against the 16-bit 9B |
|---|---|---|---|
| All | 0.8B with teachers, Q4_K_M | 535 | -4.06 |
| Clean | 0.8B with teachers, IQ3_XXS | 405 | -4.06 |
| Misspelled | 9B, IQ3_XXS | 4011 | -1.22 |
| Conversational | 0.8B with teachers, IQ3_XXS | 405 | -4.83 |
| Self-correcting | 0.8B with teachers, Q4_K_M | 535 | -4.06 |

- **Q4_K_M** shows no loss we can detect for the 9B, 2B and 0.8B. The 270M loses 5.3 points.
- **IQ3_XXS** costs the 2B and 0.8B 4 to 6 points and the 270M 21. The 9B loses only 0.2 on average.
- **Teachers and size:** without teachers the smallest file within the limit for all commands together is the 2B at Q4_K_M (1,285 MB). The 535 MB file has one seed at 4.98 points below.

**Three sensible choices**

| Need | File | MB | New products | Seconds per answer |
|---|---|---|---|---|
| Best accuracy | 9B, Q4_K_M | 5,681 | 97.2 | 2.43 |
| Balance | 2B, Q4_K_M | 1,285 | 94.8 | 0.63 |
| Smallest | 0.8B with teachers, Q4_K_M | 535 | 92.5 | about 0.35 (timed on the 0.8B without teachers) |

## 4. Speed on a CPU

![Accuracy against time](speed_accuracy.png)

- **Q4_K_M is the fastest format** for the 9B, 2B and 0.8B, 1.6 to 1.9 times as fast as 16-bit. Smaller files are slower: IQ3_XXS takes 16 to 40% longer than Q4_K_M.
- **At the same file size the larger model is slower**, 1.2 to 2.6 times in the three H3 pairs. So its better accuracy costs time.
- **This is a server CPU** (AMD EPYC 7763) on a node shared with other jobs, one request at a time. It compares files; it does not predict a laptop.
- The CPU gives nearly the same accuracy as the GPU: at most 4 of 200 answers apart.

## 5. Misspelled names of new products: three follow-ups

These were done after the scores above were known. The rules of each were fixed before its own runs or scores.

**Better training text: no gain, stopped early.** The 0.8B was trained with more damaged names (P), and also with 1,000 new product names (N). The better one had to gain 1 point on 25
products kept out of training; N gained 0.35, less than the seeds of one text differ. So the planned 33 main runs were not started, and P and N were never scored on the test
products. Right answers on 955 misspelled commands, tuning data:

| Training text | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| A: as in the dataset | 91.2 | 92.8 | 91.1 | 91.7 |
| P: more damaged names | 91.4 | 91.0 | 90.9 | 91.1 |
| N: as P, and 1,000 new names | 92.5 | 91.5 | 92.1 | 92.0 |

This was one amount of extra text, for one student. It does not show that no training text can help.

**A product list: a clear gain.** The model gives the action and the quantity. The product is the name on a list of 426 products that fits the words of the command best. New
products, mean of three seeds:

| 16-bit model | All, alone | All, with list | Misspelled, alone | Misspelled, with list |
|---|---|---|---|---|
| 9B | 96.6 | 97.7 | 93.4 | 96.4 |
| 2B | 94.0 | 95.9 | 86.9 | 93.6 |
| 2B with teachers | 94.4 | 96.4 | 87.3 | 94.1 |
| 0.8B | 90.1 | 94.6 | 80.2 | 91.7 |
| 0.8B with teachers | 93.0 | 96.4 | 83.4 | 93.7 |
| 270M | 81.2 | 90.9 | 65.2 | 85.5 |

On misspelled commands the gain is 6.8 points for the 2B, 11.4 for the 0.8B (eight seeds) and 20.3 for the 270M. All three were planned comparisons and all three hold. The same limit
as in section 3, at most 5 points below the trained 16-bit 9B *without* a list, then allows smaller files:

| Commands | Smallest file, alone | Smallest file, with list | With list, against the 9B alone |
|---|---|---|---|
| All | 0.8B with teachers, Q4_K_M (535 MB) | 0.8B, IQ3_XXS (405 MB) | -4.81 |
| Clean | 0.8B with teachers, IQ3_XXS (405 MB) | 270M, Q8_0 (292 MB) | -3.19 |
| Misspelled | 9B, IQ3_XXS (4011 MB) | 0.8B, IQ3_XXS (405 MB) | -4.92 |
| Conversational | 0.8B with teachers, IQ3_XXS (405 MB) | 270M, Q8_0 (292 MB) | -4.69 |
| Self-correcting | 0.8B with teachers, Q4_K_M (535 MB) | 0.8B, Q4_K_M (535 MB) | -4.11 |

- **The 405 MB results are close to the limit.** The 535 MB file (0.8B with teachers, Q4_K_M) with a list is only 1.0 point below the 9B without one, on all commands.
- **What is left is mostly the verb.** The list finds the right product in 99.8% of commands; the 0.8B still gets the action wrong in 4.3%, mostly *add* read as *remove*.
- **The list makes mistakes of its own:** "Ring up 14 tape" gives *ring*. On familiar products the 9B loses 0.3 points with a list, the students gain.

**Products that are not on the list: noticed, with a weak spot.** A lookup always returns some product. The program now reports a product as missing if the found name fits neither the command
nor the product the model wrote (cut-off chosen on tuning data). It was tested by taking each command's own product off the list:

| 16-bit model | Missing products noticed | False alarms | False alarms, misspelled commands |
|---|---|---|---|
| 9B | 95.4 | 0.40 | 1.58 |
| 2B | 95.4 | 0.76 | 3.03 |
| 0.8B | 95.3 | 1.08 | 4.33 |
| 0.8B with teachers | 95.4 | 1.08 | 4.31 |
| 270M | 95.3 | 1.38 | 5.53 |

- **It passes the limits fixed in advance** for the 0.8B: at least 90% noticed and at most 2% false alarms.
- **False alarms fall on damaged names:** with the 0.8B, a correctly found product is questioned in 16% of the commands with a damaged name, and never when the name is intact.
- **Other typos are the weak spot** (tuning data): 28% false alarms on two swapped letters and 37% on a neighbouring key. Real customers need a new cut-off.
- **Close relatives are missed:** without coconut oil on the list, the program takes *coconuts*.

## What to be careful about

- **Few seeds.** Three seeds per model, eight only for the 0.8B with and without teachers. A real difference of a few points can stay unconfirmed, so "not confirmed" does not mean "no effect".
- **Seeds differ mostly in unfamiliar verbs.** The 0.8B trained on labels reads add commands ("grab", "reserve") as *remove* in 6 to 290 of its answers, depending on the seed.
- **The teachers were not equal.** Qwen4 ran at 4-bit and the prompted 9B at 16-bit. H5 compares these two versions, not the models in general.
- **"No loss we can detect" has a width.** For the 2B at Q4_K_M the interval over seeds is -1.22 to +2.68. For the 9B, Q4_K_M is even slightly better than 16-bit in all three seeds; this
  was not a planned test and we cannot explain it.
- **The product list was tested under good conditions.** It came from this dataset, and its misspellings and missing products are made by rules, not by customers. A longer list
  (1,426 names) cost at most 0.2 points, but its extra names are not from a real shop.
- **One task, one language, one dataset.** Compression used calibration commands from this task's training data.

## Open questions

- **Do teachers prevent bad seeds?** Without teachers four of eight 0.8B seeds are at 88.6 to 89.1 and four at 92.2 to 92.6; with teachers all eight are between 91.1 and 93.5. The idea comes from
  these scores and needs new runs.
- **Is LoRA better for the 2B?** It has the highest student average (95.4), but one of three seeds disagrees. It was not compressed.
- **Does the product list work with real typing errors and a real shop's list?** Both are needed to set the cut-off for missing products.
- **Can the verb errors be reduced?** With a product list they are most of what is left.
- **Not done:** labels with Qwen4's probabilities (dropped before the main runs), pruning, energy, laptop speed.

## Where the details are

`main.md` (the main comparisons), `more_seeds.md` (five more seeds), `sensitivity.md` (check added afterwards), `sizes.md` (all files), `speed.md` (all timings), `copied.md` (lenient score), `product_list.md` and `missing_products.md` (section 5), `tuning.md` (choice of settings), `qwen4_decision.md`. The rules fixed in advance are in `docs/rules.md`.
