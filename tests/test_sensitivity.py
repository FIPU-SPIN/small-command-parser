from sensitivity import verb


def test_verb_skips_please_and_ignores_case_and_punctuation():
    assert verb("Please grab 4 rice vinegar.") == "grab"
    assert verb("Reserve 5 fish sauce") == "reserve"
    assert verb("Remove, 3 plums") == "remove"
