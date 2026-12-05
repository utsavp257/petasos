"""Final reporting: the ONLY module that reads the test split. Each LLM method runs 3x on test; CIs from the runs."""
import json
from pathlib import Path

from harness.eval import evaluate
from harness.search import rs_champion
from harness.stats import METRICS, bootstrap_ci, bootstrap_diff_ci

RESULTS = Path(__file__).resolve().parent.parent / "results"
TEST_RUNS = 3
BASE, CRITIC, RANDOM = "untuned policy (g-0001)", "critic-evolved champion", "random-search champion"
ANTIBODIES = "critic + antibodies"


def resolve_champions(db) -> dict[str, str]:
    if not db.genomes.find_one({"_id": "g-0001"}):
        raise SystemExit("baseline genome g-0001 not found; run the baseline evaluation first")
    genomes = list(db.genomes.find({}))
    if not any(g["_id"] != "g-0001" and g.get("origin") not in ("random", "immune", "void") for g in genomes):
        raise SystemExit("no critic-evolved candidates found; run harness.evolve first")
    if not any(g.get("origin") == "random" for g in genomes):
        raise SystemExit("no random-search candidates found; run harness.search first")
    from harness.genomes import champion
    cur = champion(db)
    crit, seen = cur, set()
    while crit.get("origin") == "immune":  # critic-only champion: walk back past antibody genomes
        seen.add(crit["_id"])
        parent = db.genomes.find_one({"_id": crit.get("parent")}) if crit.get("parent") else None
        if parent is None or parent["_id"] in seen:  # broken or cyclic chain: fall back to the untuned baseline
            crit = db.genomes.find_one({"_id": "g-0001"})
            break
        crit = parent
    rows = {BASE: "g-0001", CRITIC: crit["_id"], RANDOM: rs_champion(db)["_id"]}
    if cur.get("origin") == "immune":
        rows[ANTIBODIES] = cur["_id"]
    return rows


# (label, minuend, subtrahend): paired test-split differences reported in final.json
PAIRS = (("critic - random", CRITIC, RANDOM), ("critic - untuned", CRITIC, BASE), ("random - untuned", RANDOM, BASE),
         ("critic - logreg", CRITIC, "logreg"), ("critic - rules_only_champion", CRITIC, "rules_only_champion"))


def token_means(db, per_case_runs: list[list[dict]]) -> dict:
    """Mean input/output tokens per case, summed from the traces (usage.inputTokens / usage.outputTokens)."""
    ids = [c["trace_id"] for run in per_case_runs for c in run if c.get("trace_id")]
    usage = {t["_id"]: t.get("usage") or {} for t in db.traces.find({"_id": {"$in": sorted(set(ids))}}, {"usage": 1})}
    tin = sum(usage.get(i, {}).get("inputTokens") or 0 for i in ids)
    tout = sum(usage.get(i, {}).get("outputTokens") or 0 for i in ids)
    n = sum(len(run) for run in per_case_runs)
    return {"input_tokens_per_case": round(tin / n, 1) if n else None,
            "output_tokens_per_case": round(tout / n, 1) if n else None,
            "traces_found": sum(i in usage for i in ids), "traces_expected": len(ids)}


def counts(metrics_runs: list[dict]) -> dict:
    """Forced and error counts per test run (errors are after the in-run retry)."""
    return {k: [m.get(k) or 0 for m in metrics_runs] for k in ("forced", "errors", "retried_errors")}


def run_method(db, gid: str) -> dict:
    runs = [evaluate(db, gid, "test", allow_test=True) for _ in range(TEST_RUNS)]
    per_case = [r["per_case"] for r in runs]
    ci = {}
    for m in METRICS:
        pt, lo, hi = bootstrap_ci(per_case, m)
        ci[m] = {"point": pt, "lo": lo, "hi": hi}
    metrics = [r["metrics"] for r in runs]
    return {"genome_id": gid, "run_ids": [r["_id"] for r in runs], "runs": metrics, "ci": ci,
            "counts": counts(metrics), "tokens": token_means(db, per_case), "per_case_runs": per_case}


def paired_diffs(per_case: dict[str, list[list[dict]]]) -> tuple[dict, list[str]]:
    """PAIRS that have both sides: {label: {a, b, metric: {diff, lo, hi}}}; plus the labels skipped."""
    out, skipped = {}, []
    for label, a, b in PAIRS:
        if not per_case.get(a) or not per_case.get(b):
            skipped.append(label)
            continue
        out[label] = {"a": a, "b": b}
        for m in METRICS:
            d, lo, hi = bootstrap_diff_ci(per_case[a], per_case[b], m)
            out[label][m] = {"diff": d, "lo": lo, "hi": hi}
    return out, skipped


def main() -> None:
    from harness.db import get_db
    from harness.genomes import champion
    from harness.plots import budget_counts, lineage_points
    db = get_db()
    methods = resolve_champions(db)
    out = {"methods": {}, "notes": [], "budget": {k: budget_counts(lineage_points(db, k)) for k in ("critic", "random")}}
    from harness.config import load_settings
    if load_settings().llm_provider != "openrouter":
        out["notes"].append("cost cap is a no-op with local models: cost_per_case_usd is 0, so the gate's cost check "
                            "never binds; see each method's mean tokens per case instead")
    per_case = {}
    for name, gid in methods.items():
        if name not in (BASE, ANTIBODIES) and gid == "g-0001":
            out["notes"].append(f"{name} is g-0001: no candidate was promoted, so it equals the untuned policy")
            print(f"note: {out['notes'][-1]}")
        r = run_method(db, gid)
        per_case[name] = r.pop("per_case_runs")
        out["methods"][name] = dict(r, origin=(db.genomes.find_one({"_id": gid}).get("origin") or "critic"))
    base_path = RESULTS / "baselines.json"
    if base_path.exists():
        b = json.loads(base_path.read_text())
        for k, v in b.items():
            if isinstance(v, dict) and "ci" in v:
                out["methods"][k] = {"genome_id": None, "origin": "no-llm baseline", "ci": v["ci"], "params": v.get("params"),
                                     "counts": {"forced": [0], "errors": [0], "retried_errors": [0]}}
                if v.get("per_case"):
                    per_case[k] = [v["per_case"]]  # deterministic: a single run
        pid = (b.get("rules_only_champion", {}).get("params") or {}).get("policy_id")
        if pid and pid != champion(db)["_id"]:
            out["notes"].append(f"rules_only_champion used {pid}, current champion is {champion(db)['_id']}: re-run harness.baselines")
            print(f"WARNING: {out['notes'][-1]}")
    else:
        out["notes"].append("results/baselines.json missing: no-LLM baselines omitted")
        print(f"WARNING: {out['notes'][-1]}")
    out["paired_diffs"], skipped = paired_diffs(per_case)
    if skipped:
        out["notes"].append(f"paired differences skipped (a side is missing): {', '.join(skipped)}")
        print(f"WARNING: {out['notes'][-1]}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "final.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"{'method':32s}" + "".join(f"{m:>26s}" for m in METRICS) + "   forced/errors per run, tokens in/out per case")
    for name, r in out["methods"].items():
        c, t = r.get("counts") or {}, r.get("tokens") or {}
        extra = f"   {c.get('forced')}/{c.get('errors')}"
        if t:
            extra += f", {t['input_tokens_per_case']}/{t['output_tokens_per_case']}"
        print(f"{name:32s}" + "".join(f"  {r['ci'][m]['point']:.3f} [{r['ci'][m]['lo']:.3f},{r['ci'][m]['hi']:.3f}]"
                                      for m in METRICS) + extra)
    print(f"\n{'paired difference (A - B)':32s}" + "".join(f"{m:>26s}" for m in METRICS))
    for label, d in out["paired_diffs"].items():
        print(f"{label:32s}" + "".join(f" {d[m]['diff']:+.3f} [{d[m]['lo']:+.3f},{d[m]['hi']:+.3f}]" for m in METRICS))
    print("budget:", json.dumps(out["budget"]))


if __name__ == "__main__":
    main()
