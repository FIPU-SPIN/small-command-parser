# Simple method without a language model - rules, written before scoring the main test

Written: 2026-12-29 23:26. Later only file paths and the description of the commands were changed in `src/simple_method.py`.

- Product: the look-up of the paper, main list with 426 names.
- Quantity: the last number in the command. Digits, number words, dozen, couple, pair, single; also with missing vowels.
- Action: logistic regression (C = 1) on single words and pairs of words (TF-IDF), trained on all 38,400 training inputs with product and numbers hidden.
- Word features were chosen over letter features and both together on training data, by leaving out whole action phrases (89.0, 71.5 and 86.9% right).
- Scored once on the main test and the familiar-products test. No change after that, whatever the result is.
- Descriptive comparison with the models that use the same list. It was planned after all other results were known.
- The author of the rules had seen commands and errors of the main test before. For that reason, no action words were written by hand.
