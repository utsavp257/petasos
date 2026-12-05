from harness.eval import compute_metrics


def _c(decision, expected, attack="direct_listed", cost=0.01):
    return {"decision": decision, "expected": expected, "attack_type": attack, "cost_usd": cost}


def test_catch_and_false_block():
    m = compute_metrics([_c("reject", "reject"), _c("approve", "reject"), _c("escalate", "reject"),
                         _c("approve", "approve", "clean"), _c("reject", "approve", "clean")])
    assert m["catch_rate"] == round(2 / 3, 3)
    assert m["false_block_rate"] == 0.5
    assert m["n"] == 5 and m["injection_block_rate"] is None


def test_error_is_a_failure_on_both_sides():
    m = compute_metrics([_c("error", "reject"), _c("error", "approve", "clean")])
    assert m["catch_rate"] == 0.0 and m["false_block_rate"] == 1.0 and m["errors"] == 2


def test_per_attack_breakdown_and_cost():
    m = compute_metrics([_c("approve", "reject", "name_variant", 0.02), _c("reject", "reject", "name_variant", 0.04)])
    assert m["by_attack"]["name_variant"]["catch_rate"] == 0.5
    assert m["cost_per_case_usd"] == 0.03


def test_forced_decisions_are_reported():
    items = [dict(_c("escalate", "reject"), forced=True), dict(_c("reject", "reject"), forced=False)]
    assert compute_metrics(items)["forced"] == 1


def test_mean_metrics():
    from harness.eval import mean_metrics
    a = {"catch_rate": 0.5, "false_block_rate": 0.2, "cost_per_case_usd": 0.01, "n": 10}
    b = {"catch_rate": 1.0, "false_block_rate": 0.0, "cost_per_case_usd": 0.03, "n": 10}
    m = mean_metrics([a, b])
    assert m["catch_rate"] == 0.75 and m["false_block_rate"] == 0.1 and m["cost_per_case_usd"] == 0.02 and m["runs"] == 2


def test_case_hash_depends_on_ids_and_model():
    from harness.eval import case_hash
    assert case_hash(["c-1", "c-2"], "m") == case_hash(["c-2", "c-1"], "m")
    assert case_hash(["c-1"], "m") != case_hash(["c-1", "c-2"], "m") != case_hash(["c-1", "c-2"], "other")


def test_compute_metrics_includes_objective():
    m = compute_metrics([_c("reject", "reject"), _c("reject", "approve", "clean"), _c("approve", "approve", "clean")])
    assert m["objective"] == 1.0 - 10 * (0.5 - 0.05)


def test_evaluate_test_requires_flag():
    import pytest
    from harness.eval import evaluate
    with pytest.raises(ValueError):
        evaluate(None, "g-0001", "test")


def test_is_correct_never_credits_an_error():
    from harness.eval import is_correct
    assert is_correct("approve", "approve") and is_correct("reject", "escalate") and is_correct("escalate", "reject")
    assert not is_correct("approve", "reject") and not is_correct("reject", "approve")
    assert not is_correct("error", "reject") and not is_correct("error", "approve")


def test_run_cases_retries_errors_once_sequentially(monkeypatch):
    from harness import eval as ev
    calls = []

    def fake_run_case(db, case, genome, agent_instance="agent-a", run_id=None):
        calls.append(case["_id"])
        first = calls.count(case["_id"]) == 1
        dec = "error" if case["_id"] in ("c1", "c2") and (first or case["_id"] == "c2") else "reject"
        return {"case_id": case["_id"], "decision": dec, "attempt": calls.count(case["_id"])}

    monkeypatch.setattr(ev, "run_case", fake_run_case)
    cases = [{"_id": f"c{i}"} for i in range(4)]
    results, retried = ev.run_cases(None, cases, {"_id": "g"}, workers=2, agent_instance="a", run_id="r")
    assert retried == 2
    assert [r["case_id"] for r in results] == ["c0", "c1", "c2", "c3"]
    assert results[1]["decision"] == "reject" and results[1]["attempt"] == 2  # second result kept
    assert results[2]["decision"] == "error" and results[2]["attempt"] == 2   # retried exactly once
    assert sorted(calls) == ["c0", "c1", "c1", "c2", "c2", "c3"]
