from harness.stats import bootstrap_ci


def _run(pattern):
    # pattern: list of (expected, decision)
    return [{"case_id": f"c{i}", "expected": e, "decision": d} for i, (e, d) in enumerate(pattern)]


def test_bootstrap_ci_brackets_mean():
    pat = [("reject", "reject")] * 8 + [("reject", "approve")] * 2 + [("approve", "approve")] * 18 + [("approve", "reject")] * 2
    runs = [_run(pat), _run(pat)]
    for metric in ("catch_rate", "false_block_rate", "J"):
        mean, lo, hi = bootstrap_ci(runs, metric)  # unclamped percentiles: bracketing is a real property of the data
        assert lo < mean < hi
    mean, lo, hi = bootstrap_ci(runs, "catch_rate")
    assert mean == 0.8
    assert bootstrap_ci(runs, "catch_rate") == (mean, lo, hi)  # seeded, deterministic


def test_bootstrap_handles_single_class():
    only_bad = [_run([("reject", "reject"), ("reject", "approve"), ("reject", "reject")])]
    m, lo, hi = bootstrap_ci(only_bad, "false_block_rate")  # no negatives: undefined -> 0
    assert (m, lo, hi) == (0.0, 0.0, 0.0)
    assert all(isinstance(x, float) for x in bootstrap_ci(only_bad, "J"))
    only_good = [_run([("approve", "approve"), ("approve", "reject")])]
    assert bootstrap_ci(only_good, "catch_rate") == (0.0, 0.0, 0.0)
    assert len(bootstrap_ci([], "J")) == 3


def test_bootstrap_pairs_the_resample_across_runs():
    # run B catches exactly the risky cases run A misses. With a shared resample every bootstrap mean catch is exactly
    # 0.5 (hand-computed: each resampled case is caught in one run and missed in the other), so lo == hi == 0.5.
    # An independent resample per run would spread the interval.
    ids = [f"c{i}" for i in range(6)]
    a = [{"case_id": i, "expected": "reject", "decision": "reject" if k % 2 else "approve"} for k, i in enumerate(ids)]
    b = [{"case_id": i, "expected": "reject", "decision": "approve" if k % 2 else "reject"} for k, i in enumerate(ids)]
    assert bootstrap_ci([a, b], "catch_rate", n=200) == (0.5, 0.5, 0.5)


def test_bootstrap_diff_ci_identical_methods_is_zero():
    from harness.stats import bootstrap_diff_ci
    pat = [("reject", "reject")] * 6 + [("reject", "approve")] * 4 + [("approve", "approve")] * 9 + [("approve", "reject")]
    for metric in ("catch_rate", "false_block_rate", "J"):
        assert bootstrap_diff_ci([_run(pat)] * 3, [_run(pat)] * 2, metric) == (0.0, 0.0, 0.0)


def test_bootstrap_diff_ci_is_paired_and_signed():
    from harness.stats import bootstrap_diff_ci
    good = _run([("reject", "reject")] * 5 + [("approve", "approve")] * 5)
    bad = _run([("reject", "approve")] * 5 + [("approve", "approve")] * 5)
    assert bootstrap_diff_ci([good], [bad], "catch_rate", n=200) == (1.0, 1.0, 1.0)  # paired: every resample differs by 1
    assert bootstrap_diff_ci([bad], [good], "catch_rate", n=200) == (-1.0, -1.0, -1.0)


def test_bootstrap_diff_ci_averages_each_side_over_its_own_runs():
    import pytest
    from harness.stats import bootstrap_diff_ci
    a1 = _run([("reject", "reject")] * 4 + [("approve", "approve")] * 4)
    a2 = _run([("reject", "approve")] * 4 + [("approve", "approve")] * 4)
    b = _run([("reject", "reject")] * 2 + [("reject", "approve")] * 2 + [("approve", "approve")] * 4)
    d, lo, hi = bootstrap_diff_ci([a1, a2], [b], "catch_rate")
    assert d == pytest.approx(0.0) and lo <= d <= hi  # A mean catch 0.5, B catch 0.5
    with pytest.raises(ValueError):
        bootstrap_diff_ci([a1], [b], "accuracy")
