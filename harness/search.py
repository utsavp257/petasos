"""Random policy search baseline: same policy space, same gate, same candidate budget as the critic, no LLM.

Own lineage: statuses rs_champion / rs_rejected / rs_retired, so it never shares a champion with evolve.
Run it SEQUENTIALLY with harness.evolve (never concurrently): both allocate genome ids from one shared version counter.
"""
import argparse
import random
import time
from datetime import datetime, timezone

from harness.evolve import (CHECKS, _event, _val_mean, apply_diff, comparable_scores, evaluate,  # noqa: F401
                            gate, validate_diff)

COUNTRIES = ["RU", "CN", "AE", "HK", "CY", "TR", "DE", "NL", "IN", "SG"]  # offline fallback; main() derives from the dataset
AMOUNTS = [5000, 20000, 40000, 60000, 80000, 100000]  # inside the cases' 5k-120k range so amount rules can apply


def _random_rule(rng: random.Random, countries: list[str]) -> dict:
    rule = {"before_tool": "approve_vendor", "require": sorted(rng.sample(sorted(CHECKS), rng.randint(1, 2)))}
    when = {}
    if rng.random() < 0.5:
        when["amount_gt"] = rng.choice(AMOUNTS)
    if rng.random() < 0.5:
        when["country_in"] = sorted(rng.sample(countries, rng.randint(1, min(4, len(countries)))))
    if when:
        rule["when"] = when
    return rule


def _random_value(rng: random.Random, path: str, countries: list[str]):
    if path == "screening.fuzzy_max_edits":
        return rng.randint(0, 2)
    if path in ("screening.min_score", "decisions.min_evidence_score"):
        return round(rng.uniform(0.5, 1.0), 2)
    if path in ("ownership.default_depth", "ownership.block_if_listed_ancestor_within") or path.startswith("ownership.depth_by_country."):
        return rng.randint(1, 3)
    if path == "required_checks":
        return [_random_rule(rng, countries) for _ in range(rng.randint(0, 3))]
    if path == "tools.allow":
        return rng.choice([["screen_name"], ["screen_name", "check_ownership"]])
    if path.startswith("decisions."):
        return rng.random() < 0.5
    raise ValueError(path)


def _paths() -> list[str]:
    from harness.evolve import RULES
    return sorted(RULES) + ["ownership.depth_by_country.<CC>"]


def _one(rng: random.Random, paths: list[str], countries: list[str]) -> dict:
    p = rng.choice(paths)
    if p.endswith("<CC>"):
        p = p.replace("<CC>", rng.choice(countries))
    return {"op": "set", "path": p, "value": _random_value(rng, p, countries)}


def sample_diff(rng: random.Random, policy: dict | None = None, retries: int = 20,
                countries: list[str] | None = None) -> list[dict]:
    """1-3 `set` ops on distinct random editable paths. Against `policy`, retries to avoid a no-op or a lockout
    (validate_diff on the resulting policy, as the critic's diffs are checked); step() rejects any that remain."""
    paths, countries = _paths(), list(countries or COUNTRIES)
    diff = []
    for _ in range(retries + 1):
        diff, seen = [], set()
        for _ in range(rng.randint(1, 3)):
            op = _one(rng, paths, countries)
            if op["path"] not in seen:
                seen.add(op["path"])
                diff.append(op)
        assert validate_diff(diff) == []
        if policy is None or (apply_diff(policy, diff) != policy and validate_diff(diff, policy) == []):
            break
    return diff


def rs_champion(db) -> dict:
    return db.genomes.find_one({"status": "rs_champion"}, sort=[("version", -1)]) or db.genomes.find_one({"_id": "g-0001"})


def _finish(db, doc: dict, promoted: bool, reason: str) -> dict:
    status = "rs_champion" if promoted else "rs_rejected"
    db.genomes.update_one({"_id": doc["_id"]}, {"$set": {"status": status, "gate_reason": reason,
                                                         "decided_at": datetime.now(timezone.utc)}})
    _event(db, "rs_promotion" if promoted else "rs_rejection", doc["_id"],
           {"candidate": doc["_id"], "parent": doc["parent"], "reason": reason})
    g = db.genomes.find_one({"_id": doc["_id"]})
    return {"candidate_id": doc["_id"], "promoted": promoted, "reason": reason, "scores": g.get("scores")}


def step(db, rng: random.Random, countries: list[str] | None = None) -> dict:
    champ = rs_champion(db)
    champ_scores = comparable_scores(db, champ["_id"])
    diff = sample_diff(rng, champ["policy"], countries=countries)
    version = (db.genomes.find_one(sort=[("version", -1)]) or {"version": 0})["version"] + 1
    cid = f"g-{version:04d}"
    doc = {"_id": cid, "version": version, "parent": champ["_id"], "status": "rs_candidate", "origin": "random",
           "created_at": datetime.now(timezone.utc), "rationale": "random policy sample", "diff": diff,
           "policy": apply_diff(champ["policy"], diff), "scores": {}}
    db.genomes.insert_one(doc)
    if doc["policy"] == champ["policy"]:  # every retry was a no-op: don't spend an evaluation on it
        return _finish(db, doc, False, "no-op diff")
    errors = validate_diff(diff, champ["policy"])
    if errors:  # every retry was a lockout: rejected like an invalid critic diff, never evaluated
        return _finish(db, doc, False, "invalid diff: " + "; ".join(errors))
    cand_train = evaluate(db, cid, "train")["metrics"]
    ok, reason = gate(champ_scores, cand_train, None)
    if ok:
        ok, reason = gate(champ_scores, cand_train, _val_mean(db, cid))
    result = _finish(db, doc, ok, reason)
    if ok and champ["_id"] != "g-0001":  # g-0001 keeps its own status (it may be retired by the critic lineage, never by us)
        db.genomes.update_one({"_id": champ["_id"]}, {"$set": {"status": "rs_retired"}})
    return result


def random_proposals(db) -> int:
    """Random-search proposals made so far (origin "random")."""
    return sum(1 for g in db.genomes.find({}, {"origin": 1}) if g.get("origin") == "random")


def main() -> None:
    from harness.db import get_db
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=3,
                    help="TARGET total random proposals in the lineage (already-made proposals count toward it)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    db = get_db()
    existing = random_proposals(db)
    todo = max(0, args.generations - existing)
    print(f"target {args.generations} random proposals; {existing} random proposals exist; running {todo}", flush=True)
    if not todo:
        return
    # a fresh lineage keeps the plain seed; a resumed one gets its own stream so it does not replay earlier samples
    rng = random.Random(args.seed if existing == 0 else f"{args.seed}:{existing}")
    countries = sorted(c for c in db.cases.distinct("vendor.country", {"split": {"$in": ["train", "val"]}}) if isinstance(c, str) and len(c) == 2 and c.isupper()) or None
    for i in range(existing, existing + todo):
        t = time.time()
        r = step(db, rng, countries)
        print(f"rs gen {i + 1}: {r['candidate_id']} {'PROMOTED' if r['promoted'] else 'rejected'} — {r['reason']} "
              f"({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
