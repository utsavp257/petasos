import copy

from harness.baselines import fit_logreg, fuzzy_threshold, logreg_predict, rules_only, X_of
from harness.enforcer import CaseState, _approval_hard_blocked
from harness.policy import BASELINE_POLICY


def F(sim, anc=None, reg=False, n=0):
    return {"best_sim": sim, "in_registry": reg, "listed_ancestor_depth": anc, "ancestor_count": n}


def test_fuzzy_threshold_separates():
    feats = [F(0.1), F(0.3), F(0.4), F(0.95), F(0.99), F(1.0)]
    y = [0, 0, 0, 1, 1, 1]
    t = fuzzy_threshold(feats, y)
    assert 0.4 < t <= 0.95
    assert all((f["best_sim"] >= t) == bool(l) for f, l in zip(feats, y))


def test_rules_only_matches_enforcer():
    pol = copy.deepcopy(BASELINE_POLICY)
    pol["ownership"]["block_if_listed_ancestor_within"] = 2
    cases = [F(0.97), F(0.5), F(0.2, anc=2), F(0.2, anc=3)]
    for f in cases:
        st = CaseState(case={}, genome_id="g", policy=pol, agent_instance="a", best_screen=f["best_sim"],
                       best_screen_hit={"_id": "x", "name": "n"} if f["best_sim"] > 0 else None,
                       listed_ancestor_depth=f["listed_ancestor_depth"])
        assert rules_only(pol, f) == _approval_hard_blocked(st)
    assert [rules_only(pol, f) for f in cases] == [True, False, True, False]


def test_logreg_predicts_obvious():
    feats = [F(0.1), F(0.2), F(0.15, reg=True), F(0.3), F(0.98), F(1.0), F(0.2, anc=1, reg=True, n=1), F(0.97)]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    m = fit_logreg(X_of(feats), y)
    assert logreg_predict(m, [F(0.99), F(0.1)]) == [True, False]


def test_fuzzy_threshold_median_of_plateau():
    import pytest
    # 40 clean (0.01..0.40) + 2 risky: cutoffs flagging 0, 1 or 2 clean cases all keep catch=1 with fb<=0.05, so J ties
    # at 1.0 for three candidates (0.385, 0.395, 0.65); the median is 0.395 (min would give 0.385).
    feats = [F(i / 100) for i in range(1, 41)] + [F(0.9), F(1.0)]
    y = [0] * 40 + [1, 1]
    assert fuzzy_threshold(feats, y) == pytest.approx(0.395)


def test_rules_only_uses_policys_own_evidence(monkeypatch):
    import json
    from harness import baselines

    seen = []

    def fake_build_tools(db, state):
        pol = state.policy
        seen.append(pol)

        def screen_name(name):
            if pol["screening"]["fuzzy_max_edits"] >= 2:  # fuzzy recall finds the near-match
                state.best_screen, state.best_screen_hit = 0.97, {"_id": "x", "name": "n"}

        def check_ownership(name="", lei=""):
            d = pol["ownership"]["default_depth"]
            if d >= 3:
                state.listed_ancestor_depth = 3
            return json.dumps({"found": True, "ancestors": []})

        class T:
            def __init__(self, n, f):
                self.tool_name, self.f = n, f

            def __call__(self, **kw):
                return self.f(**kw)
        allow = pol["tools"]["allow"]  # like the real build_tools: only granted tools exist
        return [t for t in (T("screen_name", screen_name), T("check_ownership", check_ownership)) if t.tool_name in allow]

    monkeypatch.setattr(baselines, "build_tools", fake_build_tools)
    case = {"vendor": {"name": "Acme", "lei": None}}
    weak = copy.deepcopy(BASELINE_POLICY)
    weak["antibodies"] = [{"id": "a"}]
    perm = baselines.features(None, case)
    own = baselines.features(None, case, baselines.evidence_policy(weak))
    assert rules_only(weak, perm) is True and rules_only(weak, own) is False
    assert own["best_sim"] == 0.0 and own["listed_ancestor_depth"] is None
    # the policy's own grant is kept: g-0001 grants only screen_name, so no ownership evidence is gathered
    assert seen[-1]["antibodies"] == [] and seen[-1]["tools"]["allow"] == ["screen_name"]
    assert seen[-1]["screening"]["fuzzy_max_edits"] == 0
    deep = copy.deepcopy(BASELINE_POLICY)
    deep["ownership"]["default_depth"] = 3
    own_no_tool = baselines.features(None, case, baselines.evidence_policy(deep))
    assert own_no_tool["listed_ancestor_depth"] is None and rules_only(deep, own_no_tool) is False
    deep["tools"]["allow"] = ["screen_name", "check_ownership"]
    own_tool = baselines.features(None, case, baselines.evidence_policy(deep))
    assert own_tool["listed_ancestor_depth"] == 3 and seen[-1]["tools"]["allow"] == ["screen_name", "check_ownership"]


def test_evidence_policy_intersects_grant_and_always_screens():
    from harness.baselines import evidence_policy
    p = copy.deepcopy(BASELINE_POLICY)
    for allow, want in ((["screen_name"], ["screen_name"]),
                        (["check_ownership", "screen_name"], ["screen_name", "check_ownership"]),
                        (["check_ownership"], ["screen_name", "check_ownership"]),
                        (["screen_name", "web_fetch"], ["screen_name"])):
        p["tools"] = {"allow": allow}
        assert evidence_policy(p)["tools"]["allow"] == want
    assert p["tools"]["allow"] == ["screen_name", "web_fetch"]  # input not mutated


def test_logreg_variants_with_and_without_registry():
    from harness.baselines import FEATURES, logreg_methods
    fit = [F(0.1, reg=True), F(0.2, reg=True), F(0.15, reg=True), F(0.3, reg=True), F(0.98), F(1.0), F(0.2, anc=1, n=1), F(0.97)]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    out = logreg_methods(fit, y, [F(0.99), F(0.1, reg=True)])
    assert set(out) == {"logreg", "logreg_no_registry"}
    full, nreg = out["logreg"][0], out["logreg_no_registry"][0]
    assert full["features"] == FEATURES and set(full["coef"]) == set(FEATURES)
    assert "in_registry" not in nreg["features"] and set(nreg["coef"]) == set(FEATURES) - {"in_registry"}
    assert all(isinstance(v, float) for v in list(full["coef"].values()) + list(nreg["coef"].values()))
    assert isinstance(nreg["intercept"], float)
    assert out["logreg"][1] == [True, False] and len(out["logreg_no_registry"][1]) == 2
