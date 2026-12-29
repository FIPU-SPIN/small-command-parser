# Does Qwen4 join as a second teacher?

Qwen4 joins: **yes** (2026-12-25)

Rule: significantly better on Tier 1 (exact McNemar, p < 0.05) and at most 1 point worse overall.
Both teachers few-shot, 595 validation commands x 4 tiers. Qwen3.5 9B at 16-bit, Qwen4 at 4-bit.

| Correct (%) | Qwen3.5 9B | Qwen4 35B |
|---|---|---|
| All tiers | 89.7 | 90.2 |
| tier_0_clean | 97.3 | 95.1 |
| tier_1_lexical | 71.9 | 77.6 |
| tier_2_conversational | 91.1 | 91.3 |
| tier_3_cognitive | 98.7 | 96.6 |
| Valid JSON | 100.0 | 99.0 |

- Tier 1 difference: +5.7 points, p = 0.0009
- Overall difference: +0.4 points (95% interval -0.8 to +1.6)
- Runs: `results/baseline-Qwen3.5-9B-few_shot-val_a`, `results/baseline-Qwen4-35B-A3B-Q4_K_M-few_shot-val_a`
