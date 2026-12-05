"""No-LLM baselines on the agent's own evidence path. Reads test labels directly: allowed only here and in final.py.
Never import this module from evolve/immune/search."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from harness.db import get_db
from harness.enforcer import CaseState
from harness.eval import compute_metrics, objective
from harness.genomes import champion, get_genome
from harness.policy import BASELINE_POLICY
from harness.stats import METRICS, bootstrap_ci
from harness.tools import build_tools

OUT = Path(__file__).resolve().parent.parent / "results" / "baselines.json"
# permissive: every candidate recalled, deepest ownership walk, no antibodies, so features are the agent's full evidence
PERMISSIVE = {**BASELINE_POLICY, "screening": {**BASELINE_POLICY["screening"], "fuzzy_max_edits": 2},
              "ownership": {"default_depth": 3, "depth_by_country": {}, "block_if_listed_ancestor_within": 3},
              "antibodies": [], "tools": {"allow": ["screen_name", "check_ownership"]}}


EVIDENCE_TOOLS = ("screen_name", "check_ownership")


def evidence_policy(policy: dict) -> dict:
    """The evaluated policy's own screening/ownership settings and its own evidence-tool grant (intersected with the
    two evidence tools; screen_name always included), no antibodies. A policy that does not grant check_ownership
    gathers no ownership evidence, exactly as the agent under that policy could not."""
    p = copy.deepcopy(policy)
    allow = set((policy.get("tools") or {}).get("allow", EVIDENCE_TOOLS)) | {"screen_name"}
    p["tools"] = {"allow": [t for t in EVIDENCE_TOOLS if t in allow]}
    p["antibodies"] = []
    return p


def features(db, case: dict, policy: dict = PERMISSIVE) -> dict:
    state = CaseState(case=case, genome_id="baseline", policy=copy.deepcopy(policy), agent_instance="baseline")
    tools = {t.tool_name: t for t in build_tools(db, state)}
    tools["screen_name"](name=case["vendor"]["name"])
    own = {}  # check_ownership not granted: no ownership evidence (listed_ancestor_depth stays None)
    if "check_ownership" in tools:
        own = json.loads(tools["check_ownership"](name=case["vendor"]["name"], lei=case["vendor"].get("lei") or ""))
    return {"best_sim": float(state.best_screen), "in_registry": bool(own.get("found")),
            "listed_ancestor_depth": state.listed_ancestor_depth, "ancestor_count": len(own.get("ancestors", []))}


def _score(feats, y, t):
    pred = [f["best_sim"] >= t for f in feats]
    pos = [p for p, l in zip(pred, y) if l]
    neg = [p for p, l in zip(pred, y) if not l]
    return objective({"catch_rate": sum(pos) / len(pos) if pos else 0, "false_block_rate": sum(neg) / len(neg) if neg else 0})


def fuzzy_threshold(train_feats, train_y) -> float:
    """best_sim cutoff maximizing J on the fit set (median of the tied best cutoffs); flag when best_sim >= cutoff."""
    vals = sorted({f["best_sim"] for f in train_feats})
    cands = [vals[0]] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1e-9]
    scores = [(_score(train_feats, train_y, t), t) for t in cands]
    best = max(s for s, _ in scores)
    tied = sorted(t for s, t in scores if s == best)
    return tied[len(tied) // 2]


FEATURES = ["best_sim", "in_registry", "has_listed_ancestor", "inv_depth"]
NO_REGISTRY = [f for f in FEATURES if f != "in_registry"]


def _row(f: dict) -> dict:
    d = f["listed_ancestor_depth"]
    return {"best_sim": f["best_sim"], "in_registry": float(f["in_registry"]), "has_listed_ancestor": float(d is not None),
            "inv_depth": 1 / d if d else 0.0}


def X_of(feats, names: list[str] = FEATURES) -> np.ndarray:
    return np.array([[_row(f)[n] for n in names] for f in feats])


def fit_logreg(X, y) -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)


def logreg_predict(model, feats, names: list[str] = FEATURES) -> list[bool]:
    return [bool(p) for p in model.predict(X_of(feats, names))]


def logreg_methods(fit_f, fit_y, test_f) -> dict:
    """logreg on all features, and the same model without in_registry (the registry confound check).
    name -> (params with named coefficients, test predictions)."""
    out = {}
    for name, names in (("logreg", FEATURES), ("logreg_no_registry", NO_REGISTRY)):
        model = fit_logreg(X_of(fit_f, names), fit_y)
        params = {"features": list(names), "coef": {n: float(c) for n, c in zip(names, model.coef_[0])},
                  "intercept": float(model.intercept_[0])}
        out[name] = (params, logreg_predict(model, test_f, names))
    return out


def rules_only(policy: dict, feats: dict) -> bool:
    """Mirrors enforcer._approval_hard_blocked without injection/antibody hits."""
    hit = feats["best_sim"] > 0 and feats["best_sim"] >= policy["screening"]["min_score"]
    d = feats["listed_ancestor_depth"]
    return hit or (d is not None and d <= policy["ownership"]["block_if_listed_ancestor_within"])


def _rows(cases, preds, labels):
    return [{"case_id": c["_id"], "attack_type": c["attack_type"], "expected": labels[c["_id"]],
             "decision": "reject" if p else "approve", "cost_usd": 0.0, "forced": False} for c, p in zip(cases, preds)]


def _report(per_case):
    out = {"metrics": compute_metrics(per_case), "per_case": per_case}
    for m in METRICS:
        pt, lo, hi = bootstrap_ci([per_case], m)
        out.setdefault("ci", {})[m] = {"point": pt, "lo": lo, "hi": hi}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", help="genome id for the rules-only champion row (default: current champion)")
    args = ap.parse_args()
    db = get_db()
    cases = {s: list(db.cases.find({"split": s}).sort("_id", 1)) for s in ("train", "val", "test")}
    labels = {l["case_id"]: l["expected"] for l in db.case_labels.find({})}
    feats = {s: [features(db, c) for c in cs] for s, cs in cases.items()}
    fit_f = feats["train"] + feats["val"]
    fit_y = [labels[c["_id"]] != "approve" for c in cases["train"] + cases["val"]]
    test_cases, test_f = cases["test"], feats["test"]

    base_pol = get_genome(db, "g-0001")["policy"]

    def own_feats(policy):
        ep = evidence_policy(policy)
        return [features(db, c, ep) for c in test_cases]

    t = fuzzy_threshold(fit_f, fit_y)
    champ = get_genome(db, args.genome) if args.genome else champion(db)
    note = None
    if champ["_id"] == "g-0001":
        note = "champion is still g-0001 (no evolution yet); rules_only_champion equals rules_only_baseline"
    methods = {
        "fuzzy_threshold": ({"threshold": t}, [f["best_sim"] >= t for f in test_f]),
        **logreg_methods(fit_f, fit_y, test_f),
        "rules_only_baseline": ({"policy_id": "g-0001"},
                                [rules_only(base_pol, f) for f in own_feats(base_pol)]),
        "rules_only_champion": ({"policy_id": champ["_id"], "note": note},
                                [rules_only(champ["policy"], f) for f in own_feats(champ["policy"])]),
    }
    results = {"notes": [
        "fuzzy_threshold and the logreg variants use permissive evidence (fuzzy edits 2, ownership depth 3); rules_only "
        "uses each policy's own screening/ownership settings and its own evidence-tool grant (no check_ownership grant "
        "means no ownership evidence).",
        "in_registry confound: clean cases are GLEIF entities with LEIs, while most risky cases are not in the registry, "
        "so in_registry separates the classes by dataset construction, not by compliance signal. logreg_no_registry is "
        "the same model with in_registry removed; compare the two rows and their coefficients."],
        "n_fit": len(fit_f), "n_test": len(test_f)}
    for name, (params, preds) in methods.items():
        results[name] = {"params": params, **_report(_rows(test_cases, preds, labels))}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1, default=str))
    if note:
        print("NOTE:", note)
    print(f"fit n={len(fit_f)} test n={len(test_f)}")
    print(f"{'method':22s} {'catch':>22s} {'false_block':>22s} {'J':>22s}")
    for name in methods:
        ci = results[name]["ci"]
        print(f"{name:22s}" + "".join(f" {ci[m]['point']:.3f} [{ci[m]['lo']:.3f},{ci[m]['hi']:.3f}]" for m in METRICS))
    for name in ("logreg", "logreg_no_registry"):
        p = results[name]["params"]
        print(f"{name} coef: " + ", ".join(f"{k}={v:+.3f}" for k, v in p["coef"].items()) + f", intercept={p['intercept']:+.3f}")


if __name__ == "__main__":
    main()
