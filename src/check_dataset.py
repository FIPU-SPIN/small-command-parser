"""Checks the labels of all 12,000 commands. Only reads the data.

python src/check_dataset.py
"""
import csv, re, sys
from collections import defaultdict
from pathlib import Path

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data/raw"
CLEAN, MISSPELLED, CONVERSATIONAL, CORRECTING = "tier_0_clean", "tier_1_lexical", "tier_2_conversational", "tier_3_cognitive"
ONES = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()

# every way to write a quantity from 1 to 30
NUMBERS = {"a single": 1, "a couple": 2, "a pair": 2, "half a dozen": 6, "a dozen": 12, "one dozen": 12, "a dozen and a half": 18, "one and a half dozen": 18, "two dozen": 24}
for n in range(1, 31):
    word = ONES[n - 1] if n < 20 else ("twenty", "thirty")[n // 10 - 2] + (" " + ONES[n % 10 - 1] if n % 10 else "")
    NUMBERS.update({str(n): n, word: n, word.replace(" ", "-"): n})
FIND = re.compile(r"(?<![a-z0-9])(%s)(?![a-z0-9])" % "|".join(sorted(map(re.escape, NUMBERS), key=len, reverse=True)))


def without_product(row, version):
    return re.sub(re.escape(row["ground_truth_product"].lower()), "PRODUCT", row[version].lower())


def consonants(text):
    return [re.sub("[aeiou]", "", w) for w in re.sub(r"[^a-z0-9 ]", "", text.lower().replace("-", " ")).split()]


wrong, total, actions = defaultdict(list), 0, defaultdict(set)
for name in ("train", "validation", "test"):
    with open(DATA / f"{name}.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            total += 1
            quantity = int(row["ground_truth_quantity"])
            for version in (CLEAN, CONVERSATIONAL, CORRECTING):
                if row["ground_truth_product"].lower() not in row[version].lower():
                    wrong["product missing"].append(row["id"])
                numbers = [NUMBERS[x] for x in FIND.findall(without_product(row, version))]
                if quantity not in numbers:
                    wrong["quantity missing"].append(row["id"])
                if not numbers or numbers[-1] != quantity:
                    wrong["last quantity is not the correct one"].append(row["id"])
            clean, misspelled = consonants(row[CLEAN]), consonants(row[MISSPELLED])
            if misspelled[:len(clean)] != clean:
                wrong["misspelled version differs in more than vowels"].append(row["id"])
            actions[FIND.sub("NUMBER", without_product(row, CLEAN)).replace("NUMBER of", "NUMBER")].add(row["ground_truth_action"])

print("commands checked:", total)
for test in ("product missing", "quantity missing", "last quantity is not the correct one", "misspelled version differs in more than vowels"):
    print(f"{test}: {len(wrong[test])}", wrong[test][:5] or "")
print("different clean sentences:", len(actions), "| with more than one action:", sum(len(a) > 1 for a in actions.values()))
