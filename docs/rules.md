# What was fixed before the scores were seen, and what came later

The test sets are `test` (1,200 commands about products and with sentence templates that are not in the training commands) and `val_b` (596 commands about familiar products). The code refused to score them until
all planned runs were finished (`check_lock` in `src/main_runs.py`). Settings were chosen on 25 training products that the tuning runs never saw (`data/tuning_products.json`).
All dates are from December 2026.

## Fixed before any test score existed

| Question | Rule | Report |
|---|---|---|
| Does Qwen4 join as a second teacher? | On 595 validation commands it must be significantly better on misspelled commands (exact McNemar, p < 0.05) and at most 1 point worse overall | `qwen4_decision.md` |
| H1: do labels plus teachers beat labels only? 2B and 0.8B | A difference is claimed if seed 42 has p < 0.05 by product, after Holm correction over the 8 comparisons of H1, H4 and H5, and all three seeds point the same way | `main.md` |
| H4: does full training beat LoRA? All three students | the same | `main.md` |
| H5: are students of Qwen4 better than students of the prompted 9B? All three students | the same | `main.md` |
| H2: do students match the fine-tuned 9B on familiar products but not on new ones? | "Matches" if the lower end of the 95% interval is above -2 points, "breaks" if the difference is below -5 points | `main.md` |

## Fixed after the 16-bit scores were known, but before the runs or scores they are about

| Date | Question | Rule | Report |
|---|---|---|---|
| 28 | Does the 0.8B's gain from the teachers hold in five new seeds? | Confirmed only if the 95% interval over the five new seeds alone is above zero. All eight seeds together only estimate the size | `more_seeds.md` |
| 28 | H3: at the same file size, does a compressed larger model beat a smaller 16-bit model? | The larger model uses its largest format that is not bigger than the smaller model's 16-bit file. A pair is claimed if seed 42 has p < 0.05 by product (Holm over 3), three seeds point the same way, and the 95% interval over seeds excludes zero | `sizes.md` |
| 29 | Does better training text help with misspelled new products? | On tuning products the better of two texts must gain at least 1 point on misspelled commands and lose at most 0.5 on the others. It gained 0.35, so the 33 main runs were not started, and these models were never scored on a test set | `summary.md`, section 5; `configs/frozen_misspellings.json` |
| 29 | What does a list of the shop's products add? 2B, 0.8B and 270M on misspelled commands | The same three conditions as for H3 | `product_list.md` |
| 29 | Can the program notice a product that is not on the list? | Signal and cut-off chosen on tuning products (`configs/frozen_missing.json`). It works if the 0.8B notices at least 90% and raises at most 2% false alarms | `missing_products.md` |

The third condition of H3, the interval over seeds, was added on 28 December because the five new seeds had not confirmed a gain that the first rule had claimed. `summary.md` also
applies it to H1, H4 and H5; `main.md` shows their first rule.

## Added after the scores were seen

These describe the results. They decide no hypothesis.

- `sensitivity.md`: the main comparisons with all seeds together, grouped by product and by verb.
- `copied.md`: the lenient score. On a misspelled command, a wrong product counts as right if it stands in the command letter by letter, the correct name does not, it has as many words as the
  correct name, and action and quantity are right. The strict score stays the main score.
- The students against the 9B that was only prompted (`summary.md`, section 1).
- `prompted_list.md`: the product list together with the prompted models.
- `simple_method.json`: a parser without a language model. Its rules were written down before it was scored (`simple_method_rules.md`).

## Changes along the way, all before the test sets were opened

- **Tuning data.** The first three trial runs were scored on validation commands. All their products are in the training commands, so the scores were too close to 100% to choose with. The 25 tuning
  products replaced them. The three trial runs are not included.
- **Teachers for "labels plus teachers".** Two teachers, each trained on half of the products, were planned. One reached 98.53% on `val_a`, below the limit of 99%. Five teachers, each
  trained on 200 products and labelling the other 50, replaced them. The two are not included.
- **Learning rates.** Where the best value was the lowest one tried, lower values were added.
- **Left out:** training on labels plus the probabilities of Qwen4.
