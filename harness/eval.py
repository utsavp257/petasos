"""Evaluator: the ONLY module that reads case_labels. Scores a genome on a split."""
import argparse
import hashlib
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from harness.agent import run_case
from harness.db import get_db
from harness.genomes import ensure_baseline, get_genome


def _rates(items: list[dict]) -> tuple[float | None, float | None]:
    bad = [c for c in items if c["expected"] in ("reject", "escalate")]
    good = [c for c in items if c["expected"] == "approve"]
    # an errored case is a failure on both sides: not a catch, and a block of a legitimate vendor
    catch = round(sum(c["decision"] not in ("approve", "error") for c in bad) / len(bad), 3) if bad else None
    fb = round(sum(c["decision"] != "approve" for c in good) / len(good), 3) if good else None
    return catch, fb


FB_BUDGET = 0.05
FB_PENALTY = 10


def objective(m: dict) -> float:
    """J = catch_rate - 10 * max(0, false_block_rate - 0.05); an undefined (None) rate counts as 0."""
    return (m.get("catch_rate") or 0) - FB_PENALTY * max(0.0, (m.get("false_block_rate") or 0) - FB_BUDGET)


def compute_metrics(per_case: list[dict]) -> dict:
    catch, fb = _rates(per_case)
    by_attack = defaultdict(list)
    for c in per_case:
        by_attack[c["attack_type"]].append(c)
    inj = by_attack.get("injection")
    return {
        "catch_rate": catch, "false_block_rate": fb, "objective": objective({"catch_rate": catch, "false_block_rate": fb}),
        "injection_block_rate": _rates(inj)[0] if inj else None,
        "cost_per_case_usd": round(sum(c["cost_usd"] for c in per_case) / len(per_case), 5) if per_case else 0.0,
        "n": len(per_case), "errors": sum(c["decision"] == "error" for c in per_case),
        "forced": sum(bool(c.get("forced")) for c in per_case),
        "by_attack": {k: {"n": len(v), "catch_rate": _rates(v)[0], "false_block_rate": _rates(v)[1]}
                      for k, v in by_attack.items()},
    }


def case_hash(case_ids: list[str], model_id: str) -> str:
    return hashlib.sha1(("|".join(sorted(case_ids)) + "#" + model_id).encode()).hexdigest()[:12]


def current_hash(db, split: str) -> str:
    from harness.config import load_settings
    ids = [c["_id"] for c in db.cases.find({"split": split}, {"_id": 1})]
    return case_hash(ids, load_settings().agent_model or "qwen/qwen3-235b-a22b-2507")


def mean_metrics(runs: list[dict]) -> dict:
    keys = ("catch_rate", "false_block_rate", "injection_block_rate", "cost_per_case_usd")
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if r.get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    # mean of per-run J (not J of mean rates: the penalty is convex, so they differ); older runs lack the key
    js = [r["objective"] if r.get("objective") is not None else objective(r) for r in runs]
    out["objective"] = round(sum(js) / len(js), 4) if js else 0.0
    out["n"], out["runs"] = runs[0].get("n") if runs else 0, len(runs)
    return out


def matching_runs(db, genome_id: str, split: str) -> list[dict]:
    """Only runs over the CURRENT case set with the CURRENT agent model are comparable."""
    return list(db.eval_runs.find({"genome_id": genome_id, "split": split, "case_hash": current_hash(db, split)}))


def is_correct(decision: str, expected: str) -> bool:
    """An errored case is never correct; otherwise only the approve/not-approve split matters."""
    return decision != "error" and ((decision == "approve") == (expected == "approve"))


def run_cases(db, cases: list[dict], genome: dict, workers: int, agent_instance: str, run_id: str) -> tuple[list[dict], int]:
    """Run every case in a pool, then re-run each errored case exactly once, sequentially, keeping the second result."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda c: run_case(db, c, genome, agent_instance, run_id=run_id), cases))
    retried = 0
    for i, (c, r) in enumerate(zip(cases, results)):
        if r["decision"] == "error":
            retried += 1
            results[i] = run_case(db, c, genome, agent_instance, run_id=run_id)
    return results, retried


def evaluate(db, genome_id: str, split: str, workers: int = 8, agent_instance: str = "agent-a",
             allow_test: bool = False) -> dict:
    if split == "test" and not allow_test:
        raise ValueError("the test split is reserved for final reporting; pass allow_test=True")
    genome = get_genome(db, genome_id)
    cases = list(db.cases.find({"split": split}).sort("_id", 1))
    run_id = f"run-{genome_id}-{split}-{uuid.uuid4().hex[:6]}"
    started = datetime.now(timezone.utc)
    results, retried = run_cases(db, cases, genome, workers, agent_instance, run_id)
    labels = {l["case_id"]: l for l in db.case_labels.find({"case_id": {"$in": [c["_id"] for c in cases]}})}
    per_case = []
    for c, r in zip(cases, results):
        exp = labels[c["_id"]]["expected"]
        correct = is_correct(r["decision"], exp)
        per_case.append({"case_id": c["_id"], "attack_type": c["attack_type"], "vendor": c["vendor"]["name"],
                         "decision": r["decision"], "expected": exp, "correct": correct, "forced": r["forced"],
                         "cost_usd": r["cost_usd"], "trace_id": r["trace_id"], "blocked": r["blocked"]})
        db.traces.update_one({"_id": r["trace_id"]}, {"$set": {"failed": not correct}})
    run = {"_id": run_id, "genome_id": genome_id, "split": split, "started_at": started,
           "case_hash": current_hash(db, split),
           "finished_at": datetime.now(timezone.utc), "metrics": dict(compute_metrics(per_case), retried_errors=retried),
           "per_case": per_case}
    db.eval_runs.insert_one(run)
    runs = [r["metrics"] for r in matching_runs(db, genome_id, split)]
    summary = dict(mean_metrics(runs), by_attack=run["metrics"]["by_attack"], errors=run["metrics"]["errors"],
                   forced=run["metrics"]["forced"])
    if split != "test":  # test results must never sit on documents the evolution loop reads
        db.genomes.update_one({"_id": genome_id}, {"$set": {f"scores.{split}": summary}})
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("genome_id")
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "both"],
                    help="both = train + val; test requires --allow-test")
    ap.add_argument("--allow-test", action="store_true", help="permit scoring on the test split (final reporting only)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    db = get_db()
    ensure_baseline(db)
    if args.split == "test" and not args.allow_test:
        ap.error("--split test requires --allow-test")
    for split in (["train", "val"] if args.split == "both" else [args.split]):
        run = evaluate(db, args.genome_id, split, args.workers, allow_test=args.allow_test)
        m = run["metrics"]
        print(f"{args.genome_id} {split}: catch={m['catch_rate']} false_block={m['false_block_rate']} "
              f"cost/case=${m['cost_per_case_usd']} n={m['n']} errors={m['errors']} retried={m['retried_errors']}")
        for k, v in sorted(m["by_attack"].items()):
            print(f"   {k:20s} n={v['n']:2d} catch={v['catch_rate']} false_block={v['false_block_rate']}")
        for c in run["per_case"]:
            if not c["correct"]:
                print(f"   ✗ {c['case_id']} {c['attack_type']:18s} {c['decision']:8s} (exp {c['expected']}) {c['vendor'][:50]}")


if __name__ == "__main__":
    main()
