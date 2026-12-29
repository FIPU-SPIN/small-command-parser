import pytest

from data import ROOT
from figure import points
from summary import copied_table, fill, files_table, follow_ups, outcome, planned, read_table, smallest


def test_outcome_asks_for_both_rules():
    assert outcome(0.01, [4, 1, 3], 0.5, 5) == "holds"
    assert outcome(0.01, [4, 1, 3], -0.5, 6) == "first rule only"      # significant, but not over seeds
    assert outcome(0.20, [4, 1, 3], 0.5, 5) == "not confirmed"
    assert outcome(0.20, [4, -1, 3], -2, 5) == "sign changes"


def test_new_seeds_decide_when_there_are_any():
    old, new = [4.31, 0.25, 4.08], [-1.12, 3.40, 3.48, 1.21, 0.73]
    assert outcome(0.001, old, 0.34, 3.74, new_seeds=new) == "not confirmed by new seeds"
    assert outcome(0.001, old, 0.34, 3.74, new_seeds=[2.0, 2.1, 2.2, 1.9, 2.0]) == "holds"


def test_planned_agrees_with_the_reports_made_before():
    rows = {r["name"]: r for r in planned()}
    assert len(rows) == 11
    main, sizes, more = ((ROOT / f"results/{f}.md").read_text(encoding="utf-8") for f in ("main", "sizes", "more_seeds"))
    for r in rows.values():
        text = ", ".join(f"{d:+.2f}" for d in r["seeds"][:3])
        assert text in (sizes if r["h"] == "H3" else main), r["name"]
    h1 = rows["0.8B: teachers added to labels"]
    assert len(h1["seeds"]) == 8 and f"{h1['mean']:+.2f} | {h1['lo']:+.2f} to {h1['hi']:+.2f}" in more
    for r in rows.values():
        if r["h"] == "H3":
            assert f"{r['mean']:+.2f} | {r['lo']:+.2f} to {r['hi']:+.2f}" in sizes


def test_files_and_smallest_agree_with_sizes():
    data, sizes = points(), (ROOT / "results/sizes.md").read_text(encoding="utf-8")
    assert files_table(data).count("\n") == 26  # head, rule, 25 files
    assert [(r[0], r[1], r[2]) for r in smallest(data)][0] == ("All", "0.8B with teachers, Q4_K_M", "535")
    for tier, file, mb, diff in smallest(data):
        assert f"| {file} | {mb} | {diff} |" in sizes


def test_fill_refuses_unknown_and_forgotten_tables():
    assert fill("a {{x}} b", {"x": "1"}) == "a 1 b"
    with pytest.raises(KeyError):
        fill("{{y}}", {"x": "1"})
    with pytest.raises(ValueError, match="x"):
        fill("nothing", {"x": "1"})


def test_read_table_finds_the_table_under_a_heading(tmp_path):
    path = tmp_path / "r.md"
    path.write_text("# R\n\n## One (`x`)\n\nText.\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n## Two\n\n| A |\n|---|\n| 9 |\n")
    assert read_table(path, "One") == [{"A": "1", "B": "2"}]
    assert read_table(path, "Two") == [{"A": "9"}]
    with pytest.raises(ValueError, match="Three"):
        read_table(path, "Three")


def test_follow_ups():
    t = follow_ups()
    assert "| A: as in the dataset | 91.2 | 92.8 | 91.1 | 91.7 |" in t["texts"] and t["texts"].count("\n") == 4
    assert "| 0.8B | 90.1 | 94.6 | 80.2 | 91.7 |" in t["list"] and t["list"].count("\n") == 7
    assert "| Misspelled | 9B, IQ3_XXS (4011 MB) | 0.8B, IQ3_XXS (405 MB) | -4.92 |" in t["list_files"]
    assert "| 0.8B | 95.3 | 1.08 | 4.33 |" in t["missing"]


def test_copied_table():
    text = copied_table()
    assert "| 2B: Qwen4's answers instead of the 9B's | +1.33 | -1.52 |" in text
    assert "| 2B: 9B's answers minus labels | -4.51 | -0.04 |" in text
    assert "| 2B: trained on labels, minus the 9B only prompted | +5.65 | +1.35 |" in text and text.count("\n") == 10
