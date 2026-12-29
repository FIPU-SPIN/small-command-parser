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

{{accuracy}}

"Labels" and "answers" say what the student learned from. "LoRA" trains a small add-on, all other students are trained in full. Prompted models get a longer prompt with examples.

**Against the 9B that was only prompted.** Trained on labels, all three students are far better on familiar products. On new products the 2B is better, the 0.8B is not
clearly better, and the 270M is worse. This was not a planned comparison, so it is described and not tested.

{{prompted}}

**Against the trained 9B.** On familiar products the 2B and 0.8B match it (0.8 and 0.5 points lower on average); the 270M is 3.4 lower. On new products they are 2.6, 6.5 and
15.4 points lower. By the fixed limits the 2B lies between "matches" and "breaks", and the 0.8B and 270M break (for the 0.8B, seed 43 alone would not).
The gap is largest on misspelled commands: 6.6, 13.2 and 28.2 points.

![Familiar against new products](new_familiar.png)

## 2. Which planned comparisons hold

Eleven comparisons on new products were planned. Eight (H1, H4, H5) were fixed before any test score existed. The three size pairs (H3) were fixed before the
compressed files were scored, when the 16-bit scores were already known; they follow from file size alone. "Holds" means all of these: significant for seed 42 after correction, the same direction in the first
three seeds, and a 95% interval over seeds that excludes zero.

![Planned comparisons](planned.png)

{{planned}}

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

{{copied}}

- **Qwen4 is not the better teacher under the lenient score.** Its students are ahead only because it corrects spelling more often than the prompted 9B does.
- **The loss without labels on new products comes mostly from copying.** On familiar products labels stay 3.7 to 5.8 points better.
- **Models trained on labels change by at most 0.2 points,** so H1, H3, H4 and the distance to the trained 9B stay as they are.

## 3. File size

![Accuracy against file size](size_accuracy.png)

{{files}}

Seconds: median per answer, 8 threads, seed 42, see section 4. The students with teachers have the same structure and size as those without, but were not timed.

**Smallest file at most 5 points below the trained 16-bit 9B, mean of three seeds:**

{{smallest}}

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

{{texts}}

This was one amount of extra text, for one student. It does not show that no training text can help.

**A product list: a clear gain.** The model gives the action and the quantity. The product is the name on a list of 426 products that fits the words of the command best. New
products, mean of three seeds:

{{list}}

On misspelled commands the gain is 6.8 points for the 2B, 11.4 for the 0.8B (eight seeds) and 20.3 for the 270M. All three were planned comparisons and all three hold. The same limit
as in section 3, at most 5 points below the trained 16-bit 9B *without* a list, then allows smaller files:

{{list_files}}

- **The 405 MB results are close to the limit.** The 535 MB file (0.8B with teachers, Q4_K_M) with a list is only 1.0 point below the 9B without one, on all commands.
- **What is left is mostly the verb.** The list finds the right product in 99.8% of commands; the 0.8B still gets the action wrong in 4.3%, mostly *add* read as *remove*.
- **The list makes mistakes of its own:** "Ring up 14 tape" gives *ring*. On familiar products the 9B loses 0.3 points with a list, the students gain.

**Products that are not on the list: noticed, with a weak spot.** A lookup always returns some product. The program now reports a product as missing if the found name fits neither the command
nor the product the model wrote (cut-off chosen on tuning data). It was tested by taking each command's own product off the list:

{{missing}}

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
