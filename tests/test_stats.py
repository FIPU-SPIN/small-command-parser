import numpy as np
import pytest

from stats import bootstrap_diff, holm, mcnemar_exact, qwen4_joins, welch_interval, wilson


def pairs(only_a, only_b, both):
    a = np.array([1] * only_a + [0] * only_b + [1] * both, bool)
    b = np.array([0] * only_a + [1] * only_b + [1] * both, bool)
    return a, b


def gate(tier1_gain, tier1_loss, other_loss):
    """595 commands x 4 tiers for the 9B and Qwen4. Gains and losses are Qwen4's."""
    nine, qwen4 = np.ones((595, 4), bool), np.ones((595, 4), bool)
    nine[:tier1_gain, 1] = False
    qwen4[tier1_gain:tier1_gain + tier1_loss, 1] = False
    qwen4[:other_loss, 0] = False
    return nine, qwen4


def test_wilson():
    assert wilson(91, 100) == pytest.approx((0.8377, 0.9519), abs=1e-4)


def test_mcnemar():
    assert mcnemar_exact(*pairs(only_a=10, only_b=2, both=50)) == pytest.approx(158 / 4096)


def test_mcnemar_without_disagreement():
    assert mcnemar_exact(*pairs(only_a=0, only_b=0, both=50)) == 1.0


def test_holm_keeps_the_input_order():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_of_identical_results_is_zero():
    x = np.random.default_rng(1).random((50, 4)) < 0.8
    assert bootstrap_diff(x, x, n=500) == (0, 0, 0)


def test_bootstrap_resamples_whole_commands():
    # 100 of 400 commands differ in all four tiers. Interval width is 0.085 by command, 0.042 if tiers were independent.
    a = np.zeros((400, 4), bool)
    a[:100] = True
    diff, lo, hi = bootstrap_diff(a, np.zeros_like(a), n=4000)
    assert diff == 0.25 and hi - lo == pytest.approx(0.085, abs=0.01)


def test_joins_when_clearly_better():
    assert qwen4_joins(*gate(40, 10, 0))["joins"] is True


def test_stays_out_when_the_gain_is_small():
    assert qwen4_joins(*gate(6, 4, 0))["joins"] is False


def test_stays_out_when_significantly_worse_on_tier1():
    # overall loss is only 0.5 points, so only the direction of the Tier 1 difference can reject this
    result = qwen4_joins(*gate(2, 14, 0))
    assert result["tier1_p"] < 0.05 and result["overall_diff"] > -1.0 and result["joins"] is False


def test_stays_out_when_worse_overall():
    result = qwen4_joins(*gate(40, 10, 60))
    assert result["tier1_p"] < 0.05 and result["joins"] is False


def one_bad_product():
    """20 products with 10 commands each. Model a fails every command of one product, b fails nothing."""
    products = np.repeat(np.arange(20), 10)
    a, b = np.ones((200, 4), bool), np.ones((200, 4), bool)
    a[products == 7] = False
    return a, b, products


def test_bootstrap_by_product_is_not_fooled_by_one_product():
    a, b, products = one_bad_product()
    diff, lo, hi = bootstrap_diff(a, b, groups=products)
    assert diff == pytest.approx(-0.05) and lo < -0.09 and hi == 0
    assert bootstrap_diff(a, b)[2] < 0  # resampling commands would call this a clear loss


def test_permutation_by_product():
    from stats import permutation_p
    a, b, products = one_bad_product()
    assert permutation_p(a, b, products) == pytest.approx(1.0)  # one product alone can go either way
    assert mcnemar_exact(a[:, 0], b[:, 0]) < 0.01
    a[:] = True
    a[::10] = False  # one failure in every product
    assert permutation_p(a, b, products) < 0.001
    assert permutation_p(b, b, products) == 1.0


def test_seed_interval_is_the_paired_t_interval_over_seeds():
    from stats import seed_interval
    mean, lo, hi = seed_interval([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0) and hi - 2.0 == pytest.approx(4.302653 / 3 ** 0.5, abs=1e-4) and lo == pytest.approx(4.0 - hi)


def test_welch_interval_matches_scipy():
    from scipy.stats import ttest_ind
    a, b = [94.0, 94.4, 93.8], [89.1, 92.6, 88.6, 92.2, 88.9, 89.1, 92.3, 92.6]
    ci = ttest_ind(a, b, equal_var=False).confidence_interval()
    assert welch_interval(a, b) == pytest.approx((np.mean(a) - np.mean(b), ci.low, ci.high))
