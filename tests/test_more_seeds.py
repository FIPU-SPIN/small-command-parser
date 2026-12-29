from more_seeds import confirmed


def test_confirmed_needs_the_whole_interval_of_the_new_seeds_above_zero():
    assert confirmed([2.0, 3.0, 2.5, 3.5, 2.2])
    assert not confirmed([4.3, 0.2, 4.1, -1.0, 0.5])  # positive on average, but too uncertain
    assert not confirmed([-2.0, -3.0, -2.5, -3.5, -2.2])
