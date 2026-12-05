import random
from datetime import datetime, timezone

import pytest

from harness import final, search
from harness.evolve import apply_diff, validate_diff
from harness.policy import BASELINE_POLICY

NOW = datetime.now(timezone.utc)
M = {"catch_rate": 0.5, "false_block_rate": 0.0, "objective": 0.5, "cost_per_case_usd": 0.001, "n": 1, "runs": 1}


class _Coll:
    def __init__(self):
        self.docs = []

    def insert_one(self, d):
        self.docs.append(d)

    def _match(self, d, f):
        return all(d.get(k) == v for k, v in f.items())

    def find_one(self, f=None, proj=None, sort=None):
        hits = [d for d in self.docs if self._match(d, f or {})]
        if sort:
            hits.sort(key=lambda d: d.get(sort[0][0] if isinstance(sort, list) else sort[0], 0), reverse=True)
        return hits[0] if hits else None

    def find(self, f=None, *a, **k):
        return [d for d in self.docs if self._match(d, f or {})]

    def count_documents(self, f):
        return len(self.find(f))

    def update_one(self, f, u):
        self.find_one(f).update(u["$set"])


class FakeDb:
    def __init__(self):
        self.genomes, self.events = _Coll(), _Coll()
        self.genomes.insert_one({"_id": "g-0001", "version": 1, "parent": None, "status": "champion",
                                 "policy": BASELINE_POLICY, "scores": {}})


def test_sample_diff_always_valid():
    rng = random.Random(0)
    paths = set()
    for _ in range(500):
        d = search.sample_diff(rng)
        assert 1 <= len(d) <= 3 and validate_diff(d) == []
        assert all(o["op"] == "set" for o in d)
        paths |= {o["path"] for o in d}
    assert any(p.startswith("ownership.depth_by_country.") for p in paths)
    assert {"required_checks", "tools.allow", "screening.min_score"} <= paths


def test_sample_diff_avoids_noop():
    rng = random.Random(1)
    for _ in range(200):
        assert apply_diff(BASELINE_POLICY, search.sample_diff(rng, BASELINE_POLICY)) != BASELINE_POLICY


def _patch(monkeypatch, val_j):
    def fake_eval(db, gid, split, *a, **k):
        return {"metrics": dict(M, objective=0.9), "per_case": [], "finished_at": NOW}
    monkeypatch.setattr(search, "evaluate", fake_eval)
    monkeypatch.setattr(search, "comparable_scores", lambda db, gid: {"train": M, "val": M})
    monkeypatch.setattr(search, "_val_mean", lambda db, gid: dict(M, objective=val_j))


def test_random_lineage_separate_from_critic(monkeypatch):
    db = FakeDb()
    _patch(monkeypatch, 0.8)
    r1 = search.step(db, random.Random(0))
    assert r1["promoted"]
    g = db.genomes.find_one({"_id": r1["candidate_id"]})
    assert g["origin"] == "random" and g["status"] == "rs_champion" and g["parent"] == "g-0001"
    assert db.genomes.find_one({"_id": "g-0001"})["status"] == "champion"  # critic champion untouched
    assert search.rs_champion(db)["_id"] == g["_id"]
    r2 = search.step(db, random.Random(1))
    g2 = db.genomes.find_one({"_id": r2["candidate_id"]})
    assert g2["parent"] == g["_id"] and g["status"] == "rs_retired"
    assert not any(d["status"] == "champion" and d.get("origin") == "random" for d in db.genomes.docs)


def test_random_rejection_status(monkeypatch):
    db = FakeDb()
    _patch(monkeypatch, 0.1)
    r = search.step(db, random.Random(0))
    assert not r["promoted"] and db.genomes.find_one({"_id": r["candidate_id"]})["status"] == "rs_rejected"
    assert search.rs_champion(db)["_id"] == "g-0001"


def test_final_requires_existing_champions():
    db = FakeDb()
    with pytest.raises(SystemExit, match="critic"):
        final.resolve_champions(db)
    db.genomes.insert_one({"_id": "g-0002", "version": 2, "status": "rejected", "origin": None})
    with pytest.raises(SystemExit, match="random"):
        final.resolve_champions(db)
    db.genomes.insert_one({"_id": "g-0003", "version": 3, "status": "rs_rejected", "origin": "random"})
    m = final.resolve_champions(db)
    assert m == {"untuned policy (g-0001)": "g-0001", "critic-evolved champion": "g-0001", "random-search champion": "g-0001"}


class _Traces:
    def __init__(self, docs):
        self.docs = docs

    def find(self, q, proj=None):
        return [d for d in self.docs if d["_id"] in q["_id"]["$in"]]


def test_final_run_computes_ci(monkeypatch):
    pc = [{"case_id": f"c{i}", "expected": "reject" if i < 5 else "approve", "decision": "reject" if i < 4 or i == 9 else "approve",
           "trace_id": f"t{i}"} for i in range(10)]
    n = iter(range(10))
    monkeypatch.setattr(final, "evaluate", lambda db, gid, split, **k: {"_id": f"run-{next(n)}", "per_case": pc,
                                                                       "metrics": dict(M, forced=1, errors=0, retried_errors=2)})
    db = type("D", (), {"traces": _Traces([{"_id": f"t{i}", "usage": {"inputTokens": 100, "outputTokens": 10}} for i in range(10)])})()
    out = final.run_method(db, "g-0001")
    assert len(out["runs"]) == 3 and set(out["ci"]) == {"catch_rate", "false_block_rate", "J"}
    assert out["ci"]["catch_rate"]["point"] == pytest.approx(0.8)
    assert out["run_ids"] == ["run-0", "run-1", "run-2"]
    assert out["counts"] == {"forced": [1, 1, 1], "errors": [0, 0, 0], "retried_errors": [2, 2, 2]}
    # each run lists the same 10 trace ids; mean is over 30 case-runs: 3 * 10 * 100 / 30
    assert out["tokens"]["input_tokens_per_case"] == 100.0 and out["tokens"]["output_tokens_per_case"] == 10.0
    assert len(out["per_case_runs"]) == 3


def test_final_token_means_ignore_missing_usage():
    db = type("D", (), {"traces": _Traces([{"_id": "a", "usage": {"inputTokens": 30}}, {"_id": "b", "usage": {}}])})()
    t = final.token_means(db, [[{"trace_id": "a"}, {"trace_id": "b"}]])
    assert t["input_tokens_per_case"] == 15.0 and t["output_tokens_per_case"] == 0.0
    assert final.token_means(db, [])["input_tokens_per_case"] is None


def test_final_paired_diffs_cover_the_brief_pairs():
    def pc(caught):
        return [{"case_id": f"c{i}", "expected": "reject" if i < 4 else "approve",
                 "decision": "reject" if i < caught else "approve"} for i in range(8)]
    per_case = {final.CRITIC: [pc(4)] * 3, final.RANDOM: [pc(2)] * 3, final.BASE: [pc(0)] * 3,
                "logreg": [pc(4)], "rules_only_champion": [pc(1)]}
    out, skipped = final.paired_diffs(per_case)
    assert skipped == [] and set(out) == {"critic - random", "critic - untuned", "random - untuned", "critic - logreg",
                                          "critic - rules_only_champion"}
    assert out["critic - untuned"]["catch_rate"] == {"diff": 1.0, "lo": 1.0, "hi": 1.0}
    assert out["critic - logreg"]["J"] == {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    assert out["critic - random"]["a"] == final.CRITIC and out["critic - random"]["catch_rate"]["diff"] == 0.5
    del per_case["logreg"]
    out, skipped = final.paired_diffs(per_case)
    assert skipped == ["critic - logreg"] and "critic - logreg" not in out


def test_plots_offline(tmp_path, monkeypatch):
    from harness import plots
    runs = {("g-0001", "train"): 0.5, ("g-0001", "val"): 0.5, ("g-0003", "train"): 0.3}  # g-0003: rejected at train gate

    def fake_matching(db, gid, split):
        j = runs.get((gid, split))
        return [{"metrics": {"objective": j}, "finished_at": NOW}] if j is not None else []
    monkeypatch.setattr(plots, "matching_runs", fake_matching)
    db = FakeDb()
    assert plots.plot_evolution(db, tmp_path / "e.png") is False  # no candidates: still writes a figure
    db.genomes.insert_one({"_id": "g-0002", "version": 2, "status": "rejected", "gate_reason": "invalid diff"})
    db.genomes.insert_one({"_id": "g-0003", "version": 3, "status": "rs_rejected", "origin": "random", "gate_reason": "x"})
    assert plots.plot_evolution(db, tmp_path / "e2.png") is True
    rnd = plots.lineage_points(db, "random")
    assert rnd[1]["train_j"] == 0.3 and rnd[1]["val_j"] is None and not rnd[1]["invalid"]  # train-rejected candidate plotted
    crit = plots.lineage_points(db, "critic")
    assert crit[1]["invalid"] and plots.budget_counts(crit) == {"proposals": 1, "valid": 0, "reached_val": 0, "promotions": 0}
    assert plots.budget_counts(rnd) == {"proposals": 1, "valid": 1, "reached_val": 0, "promotions": 0}
    ci = {m: {"point": 0.5, "lo": 0.4, "hi": 0.6} for m in ("catch_rate", "false_block_rate", "J")}
    plots.plot_test({"methods": {"a": {"ci": ci}, "b (x)": {"ci": ci}}}, tmp_path / "t.png")
    assert all((tmp_path / n).stat().st_size > 0 for n in ("e.png", "e2.png", "t.png"))


def test_plots_ignore_stale_runs_and_missing_baseline(tmp_path, monkeypatch):
    from harness import plots
    monkeypatch.setattr(plots, "matching_runs", lambda db, gid, split: [])  # only stale runs exist in the DB
    db = FakeDb()
    db.genomes.insert_one({"_id": "g-0002", "version": 2, "status": "champion", "gate_reason": "x"})
    pts = plots.lineage_points(db, "critic")
    assert all(p["train_j"] is None and p["val_j"] is None for p in pts)
    empty = FakeDb()
    empty.genomes.docs.clear()
    assert plots.plot_evolution(empty, tmp_path / "x.png") is False and (tmp_path / "x.png").exists()


def test_search_noop_diff_not_evaluated(monkeypatch):
    db = FakeDb()
    _patch(monkeypatch, 0.9)
    monkeypatch.setattr(search, "sample_diff", lambda rng, policy=None, **k: [
        {"op": "set", "path": "screening.min_score", "value": BASELINE_POLICY["screening"]["min_score"]}])
    monkeypatch.setattr(search, "evaluate", lambda *a, **k: pytest.fail("no-op diff must not be evaluated"))
    r = search.step(db, random.Random(0))
    assert not r["promoted"] and r["reason"] == "no-op diff"
    assert db.genomes.find_one({"_id": r["candidate_id"]})["status"] == "rs_rejected"


def test_sample_diff_uses_given_countries_and_amounts():
    rng = random.Random(3)
    for _ in range(300):
        for o in search.sample_diff(rng, countries=["QA", "KZ"]):
            if o["path"].startswith("ownership.depth_by_country."):
                assert o["path"][-2:] in ("QA", "KZ")
            for r in (o["value"] if o["path"] == "required_checks" else []):
                assert set(r.get("when", {}).get("country_in", [])) <= {"QA", "KZ"}
                assert r.get("when", {}).get("amount_gt", 5000) in search.AMOUNTS


def test_final_critic_row_walks_past_immune():
    db = FakeDb()
    db.genomes.insert_one({"_id": "g-0002", "version": 2, "status": "retired", "parent": "g-0001"})
    db.genomes.insert_one({"_id": "g-0003", "version": 3, "status": "champion", "origin": "immune", "parent": "g-0002"})
    db.genomes.insert_one({"_id": "g-0004", "version": 4, "status": "rs_rejected", "origin": "random", "parent": "g-0001"})
    m = final.resolve_champions(db)
    assert m[final.CRITIC] == "g-0002" and m[final.ANTIBODIES] == "g-0003" and m[final.RANDOM] == "g-0001"


def test_final_parent_walk_terminates_on_missing_parent_and_cycle():
    db = FakeDb()
    db.genomes.insert_one({"_id": "g-0002", "version": 2, "status": "retired", "parent": "g-0001"})
    db.genomes.insert_one({"_id": "g-0003", "version": 3, "status": "rs_rejected", "origin": "random", "parent": "g-0001"})
    db.genomes.insert_one({"_id": "g-0005", "version": 5, "status": "champion", "origin": "immune", "parent": "g-0004"})
    db.genomes.insert_one({"_id": "g-0004", "version": 4, "status": "retired", "origin": "immune", "parent": "g-0099"})  # missing
    assert final.resolve_champions(db)[final.CRITIC] == "g-0001"
    db.genomes.find_one({"_id": "g-0004"})["parent"] = "g-0004"  # self-cycle mid-chain
    assert final.resolve_champions(db)[final.CRITIC] == "g-0001"


def test_final_main_offline(tmp_path, monkeypatch, capsys):
    import json
    from harness import plots
    def pc(caught):
        return [{"case_id": f"c{i}", "expected": "reject" if i < 4 else "approve", "trace_id": f"t{i}",
                 "decision": "reject" if i < caught else "approve"} for i in range(8)]
    rows = {final.BASE: "g-0001", final.CRITIC: "g-0002", final.RANDOM: "g-0003"}
    caught = {"g-0001": 0, "g-0002": 4, "g-0003": 2}

    def fake_run_method(db, gid):
        ci = {m: {"point": 0.5, "lo": 0.4, "hi": 0.6} for m in ("catch_rate", "false_block_rate", "J")}
        return {"genome_id": gid, "run_ids": ["r1", "r2", "r3"], "runs": [M] * 3, "ci": ci,
                "counts": {"forced": [0] * 3, "errors": [0] * 3, "retried_errors": [0] * 3},
                "tokens": {"input_tokens_per_case": 10.0, "output_tokens_per_case": 1.0}, "per_case_runs": [pc(caught[gid])] * 3}
    db = FakeDb()
    db.genomes.insert_one({"_id": "g-0002", "version": 2, "status": "champion", "origin": None})
    db.genomes.insert_one({"_id": "g-0003", "version": 3, "status": "rs_champion", "origin": "random"})
    db.genomes.find_one({"_id": "g-0001"})["status"] = "retired"
    monkeypatch.setattr("harness.db.get_db", lambda: db)
    monkeypatch.setattr(final, "resolve_champions", lambda db: rows)
    monkeypatch.setattr(final, "run_method", fake_run_method)
    monkeypatch.setattr(plots, "lineage_points", lambda db, k: [])
    monkeypatch.setattr("harness.config.load_settings", lambda: type("S", (), {"llm_provider": "ollama"})())
    monkeypatch.setattr(final, "RESULTS", tmp_path)
    ci = {m: {"point": 0.5, "lo": 0.4, "hi": 0.6} for m in ("catch_rate", "false_block_rate", "J")}
    (tmp_path / "baselines.json").write_text(json.dumps({
        "notes": ["x"], "logreg": {"params": {}, "ci": ci, "per_case": pc(3)},
        "rules_only_champion": {"params": {"policy_id": "g-0002"}, "ci": ci, "per_case": pc(1)}}))
    final.main()
    out = json.loads((tmp_path / "final.json").read_text())
    assert out["methods"][final.CRITIC]["run_ids"] == ["r1", "r2", "r3"] and "per_case_runs" not in out["methods"][final.CRITIC]
    assert set(out["paired_diffs"]) == {"critic - random", "critic - untuned", "random - untuned", "critic - logreg",
                                        "critic - rules_only_champion"}
    assert out["methods"]["logreg"]["counts"]["errors"] == [0]
    assert any("no-op with local models" in n for n in out["notes"])
    printed = capsys.readouterr().out
    assert "paired difference" in printed and "critic - logreg" in printed


def test_sample_diff_never_samples_lockout_policies():
    from harness.evolve import lockout_errors
    rng = random.Random(5)
    for _ in range(300):
        d = search.sample_diff(rng, BASELINE_POLICY)
        assert validate_diff(d, BASELINE_POLICY) == [] and lockout_errors(apply_diff(BASELINE_POLICY, d)) == []


def test_search_rejects_lockout_without_evaluating(monkeypatch):
    db = FakeDb()
    _patch(monkeypatch, 0.9)
    monkeypatch.setattr(search, "sample_diff", lambda rng, policy=None, **k: [
        {"op": "set", "path": "required_checks", "value": [{"before_tool": "approve_vendor", "require": ["check_ownership"]}]}])
    monkeypatch.setattr(search, "evaluate", lambda *a, **k: pytest.fail("lockout diff must not be evaluated"))
    r = search.step(db, random.Random(0))
    assert not r["promoted"] and r["reason"].startswith("invalid diff:")


def test_plot_test_has_j_panel_and_draw_has_no_floor(tmp_path):
    import inspect
    from harness import plots
    assert "floor" not in inspect.signature(plots._draw).parameters
    ci = {"catch_rate": {"point": 0.9, "lo": 0.8, "hi": 1.0}, "false_block_rate": {"point": 0.1, "lo": 0.0, "hi": 0.2},
          "J": {"point": -0.4, "lo": -1.2, "hi": 0.3}}
    labels = plots.plot_test({"methods": {"a": {"ci": ci}, "b": {"ci": ci}}}, tmp_path / "t.png")
    assert len(labels) == 2 and "J" in labels[1] and (tmp_path / "t.png").stat().st_size > 0
