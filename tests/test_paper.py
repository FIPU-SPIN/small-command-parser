"""The tables of the paper agree with the reports, which are made by other code."""
import pytest

import paper_tables as p
from data import ROOT
from main_runs import EXTRA_SEEDS
from summary import read_table

ROW = {"ground_truth_product": "Beef Brisket", "ground_truth_quantity": "12", "tier_0_clean": "Grab twelve beef brisket, please.", "tier_1_lexical": "grb twelve bf brskt pls"}


@pytest.mark.parametrize("quantity", ["12", "twelve", "a dozen", "twenty-one", "twenty one", "thirty"])
def test_template_hides_product_and_quantity(quantity):
    assert p.template({**ROW, "tier_0_clean": f"Grab {quantity} beef brisket, please."}) == "grab <quantity> <product>, please."


def test_damaged_means_the_product_name_itself():
    assert p.damaged(ROW) and not p.damaged({**ROW, "tier_1_lexical": "grb twelve beef brisket pls"})


def test_emr_agrees_with_the_reports():
    rows = {(r["Model"], r["Format"]): r for r in read_table(ROOT / "results/sizes.md", "New products")}
    for (model, name), form in [((m, n), f) for m, n in (("2b-A", "2B"), ("0.8b-A", "0.8B")) for f in ("16-bit", "Q4_K_M")]:
        assert rows[name, form]["All"].startswith(f"{p.emr(model, form=form).mean():.1f} ")
    lenient = {r["Model"]: r for r in read_table(ROOT / "results/copied.md", "New products")}
    assert f"{p.emr('2b-C', kind=p.LENIENT).mean():.1f}" == lenient["2b-C"]["All, lenient"]
    assert f"{p.prompted('Qwen3.5-9B', kind=p.LENIENT):.1f}" == lenient["Qwen3.5-9B, only prompted"]["All, lenient"]
    assert len(p.emr("0.8b-A", seeds=p.EIGHT)) == 3 + len(EXTRA_SEEDS)


def test_errors_agree_with_the_report():
    old = {r["Model"]: r for r in read_table(ROOT / "results/product_list.md", "What is wrong")}
    assert f"| Qwen3.5 0.8B, fine-tuned | {old['0.8B']['Action']} | {old['0.8B']['Quantity']} | {old['0.8B']['Product']} |" in p.errors()
