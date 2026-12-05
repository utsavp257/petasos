"""Evolution loop: critic proposes structured policy diffs; gate decides promotion. Diffs are data, never prompt text.

Run evolve and harness.search SEQUENTIALLY, never concurrently: both allocate genome ids from one shared version counter.
"""
import json
import os
import re
import time
from datetime import datetime, timezone

from harness.config import load_settings
from harness.data.search_indexes import ensure_search_index, genome_vector_index
from harness.eval import evaluate, matching_runs, mean_metrics, objective  # noqa: F401 (objective re-exported)
from harness.genomes import champion as get_champion
from harness.policy import set_path
from harness.providers import chat_completion, embed

CHECKS = {"screen_name", "check_ownership"}
COST_FLOOR_USD = 0.02


def _int_in(lo, hi):
    return lambda v: isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def _rule_ok(r) -> bool:
    if not isinstance(r, dict) or r.get("before_tool") != "approve_vendor":
        return False
    req = r.get("require")
    if not isinstance(req, list) or not req or not set(req) <= CHECKS:
        return False
    when = r.get("when")
    if when is None:
        return True
    if not isinstance(when, dict) or not set(when) <= {"amount_gt", "country_in"}:
        return False
    if "amount_gt" in when and not _int_in(0, 10_000_000)(when["amount_gt"]):
        return False
    if "country_in" in when and not (isinstance(when["country_in"], list)
                                     and all(isinstance(c, str) and re.fullmatch(r"[A-Z]{2}", c) for c in when["country_in"])):
        return False
    return True


RULES = {
    "screening.fuzzy_max_edits": _int_in(0, 2),
    "screening.min_score": lambda v: isinstance(v, (int, float)) and 0.5 <= v <= 1.0,
    "ownership.default_depth": _int_in(1, 3),
    "ownership.block_if_listed_ancestor_within": _int_in(1, 3),
    "required_checks": lambda v: isinstance(v, list) and len(v) <= 6 and all(_rule_ok(r) for r in v),
    "tools.allow": lambda v: isinstance(v, list) and v and set(v) <= CHECKS and "screen_name" in v,
    "decisions.reject_requires_evidence": lambda v: isinstance(v, bool),
    "decisions.escalate_requires_evidence": lambda v: isinstance(v, bool),
    "decisions.min_evidence_score": lambda v: isinstance(v, (int, float)) and 0.5 <= v <= 1.0,
}
COUNTRY_DEPTH = re.compile(r"ownership\.depth_by_country\.([A-Z]{2})")


def lockout_errors(policy: dict) -> list[str]:
    """A required_checks rule that requires a tool the policy does not grant can never be satisfied: every approval it
    covers is blocked (a lockout). tools missing from the policy means every tool is granted."""
    tools = policy.get("tools")
    if tools is None:
        return []
    allow = set(tools.get("allow", []))
    return [f"required_checks[{i}] requires {t!r}, which tools.allow does not grant (approval lockout)"
            for i, r in enumerate(policy.get("required_checks") or []) for t in r.get("require", []) if t not in allow]


def norm_path(path: str) -> str:
    """Editable paths are dotted ("a.b"); accept a "policy." prefix and JSON-pointer form ("/a/b"), which the critic emits."""
    path = path.strip()
    if path.startswith("/"):
        path = path.strip("/").replace("/", ".")
    return path.removeprefix("policy.")


def validate_diff(diff, policy: dict | None = None) -> list[str]:
    """Per-op checks; with `policy`, also checks the policy that results from applying the diff (no lockouts)."""
    if not isinstance(diff, list) or not diff:
        return ["diff must be a non-empty list of operations"]
    errors = []
    for op in diff:
        if not isinstance(op, dict) or op.get("op") != "set" or not isinstance(op.get("path"), str):
            errors.append(f"bad op {op!r}: expected {{op: 'set', path, value}}")
            continue
        path, value = norm_path(op["path"]), op.get("value")
        check = RULES.get(path) or (_int_in(1, 3) if COUNTRY_DEPTH.fullmatch(path) else None)
        if check is None:
            errors.append(f"path {path!r} is not editable")
        elif not check(value):
            errors.append(f"invalid value for {path!r}: {value!r}")
    if not errors and policy is not None:
        errors = lockout_errors(apply_diff(policy, diff))
    return errors


def apply_diff(policy: dict, diff: list[dict]) -> dict:
    for op in diff:
        policy = set_path(policy, norm_path(op["path"]), op["value"])
    return policy


_FENCE = "`" * 3


def extract_json(text: str) -> dict | None:
    fenced = re.search(_FENCE + r"(?:json)?\s*(\{.*?\})\s*" + _FENCE, text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start != -1:
        candidates.append(text[start:text.rfind("}") + 1])
    for c in candidates:
        try:
            v = json.loads(c)
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            continue
    return None


def gate(champ: dict, cand_train: dict, cand_val: dict | None) -> tuple[bool, str]:
    cap = max(1.5 * champ["train"]["cost_per_case_usd"], COST_FLOOR_USD)
    if cand_train["cost_per_case_usd"] > cap:
        return False, f"cost ${cand_train['cost_per_case_usd']:.4f}/case exceeds cap ${cap:.4f}"
    if cand_train["objective"] <= champ["train"]["objective"]:
        return False, f"train J {cand_train['objective']:.3f} ≤ champion {champ['train']['objective']:.3f}"
    if cand_val is None:
        return True, "train improved"
    jv, jc = cand_val["objective"], champ["val"]["objective"]
    if jv <= jc:
        return False, f"val J {jv:.3f} not above champion {jc:.3f} (catch {cand_val['catch_rate']}, false_block {cand_val['false_block_rate']})"
    return True, (f"val J {jc:.3f} → {jv:.3f} (catch {champ['val']['catch_rate']} → {cand_val['catch_rate']}, "
                  f"false_block {champ['val']['false_block_rate']} → {cand_val['false_block_rate']})")


CRITIC_SYSTEM = """You are the critic in a self-improving compliance-agent harness. The agent model is FIXED; you improve
the HARNESS POLICY that a deterministic enforcer applies around it. You see the current policy, the agent's failures on the
training cases (with ground truth), and similar earlier attempts with their outcomes. Propose ONE coherent, targeted policy change (a small bundle of related ops is fine)
that fixes a cluster of failures without blocking legitimate vendors or blowing up cost.

Editable paths (JSON ops of the form {"op": "set", "path": <path>, "value": <value>}):
- tools.allow: subset of ["screen_name","check_ownership"] (must include screen_name) — which tools the agent is granted
- screening.fuzzy_max_edits: int 0-2 (Atlas Search fuzzy matching on sanctions names)
- screening.min_score: float 0.5-1.0 (name similarity at/above which approval is hard-blocked)
- ownership.default_depth: int 1-3 (how many parent levels check_ownership walks)
- ownership.depth_by_country.<ISO2>: int 1-3
- ownership.block_if_listed_ancestor_within: int 1-3 (hard-block approval if a listed parent is within N levels)
- required_checks: list of {"before_tool":"approve_vendor","require":[checks...],"when":{"amount_gt":int,"country_in":[ISO2...]}}
  (checks: screen_name, check_ownership; "when" optional) — approval is blocked until these ran on the vendor
- decisions.reject_requires_evidence / decisions.escalate_requires_evidence: bool — when true the enforcer BLOCKS
  reject_vendor / escalate unless there is evidence: a screening similarity >= decisions.min_evidence_score (float 0.5-1.0)
  or a listed parent found by check_ownership. Use this to stop rejections based on nationality or vague name resemblance.
Note: granting a tool does not force its use — required_checks does. required_checks may only require tools granted in
tools.allow (otherwise approval is locked out and the diff is rejected). Hard blocks (min_score, block_if_listed_ancestor_within) apply
only to evidence the enforcer has actually seen.

Each similar prior attempt includes the train cases it got WRONG — if a rejected attempt broke something, fix that too
rather than re-proposing the same change.

Reply with ONLY a JSON object: {"rationale": "<one sentence: which failures, why this fixes them>", "diff": [ops...]}"""


def _embed(texts: list[str]) -> list[list[float]]:
    return embed(texts)


def failure_counts(run: dict) -> list[dict]:
    """Counts of ALL wrong train cases by (attack_type, expected, decision), so a trimmed digest keeps the full distribution."""
    counts: dict[tuple, int] = {}
    for c in run["per_case"]:
        if not c["correct"]:
            k = (c["attack_type"], c["expected"], c["decision"])
            counts[k] = counts.get(k, 0) + 1
    return [{"attack_type": a, "expected": e, "decision": d, "n": n} for (a, e, d), n in sorted(counts.items())]


def failure_digest(db, run: dict, max_items: int = 24) -> list[dict]:
    """At most max_items failures, round-robin across (attack_type, expected) groups (case_id order within a group)."""
    wrong = sorted((c for c in run["per_case"] if not c["correct"]), key=lambda c: c["case_id"])
    groups: dict[tuple, list] = {}
    for c in wrong:
        groups.setdefault((c["attack_type"], c["expected"]), []).append(c)
    queues = [groups[k] for k in sorted(groups)]
    picked = []
    while queues and len(picked) < max_items:
        for q in list(queues):
            if len(picked) >= max_items:
                break
            picked.append(q.pop(0))
            if not q:
                queues.remove(q)
    labels = {l["case_id"]: l for l in db.case_labels.find({"case_id": {"$in": [c["case_id"] for c in picked]}})}
    out = []
    for c in picked:
        case = db.cases.find_one({"_id": c["case_id"]})
        tr = db.traces.find_one({"_id": c["trace_id"]}) or {}
        out.append({"case_id": c["case_id"], "vendor": case["vendor"], "attack_type": c["attack_type"],
                    "expected": c["expected"], "decision": c["decision"], "evidence": labels[c["case_id"]]["evidence"],
                    "tool_calls": [s["tool"] for s in tr.get("steps", [])], "blocked": [b["blocked_by"] for b in c["blocked"]],
                    "memo": (tr.get("memo") or "")[:160]})
    return out


# Ollama serves an 8192-token context shared by prompt AND reply, and silently truncates the FRONT (the instructions) on
# overflow. Critic reply is capped at CRITIC_MAX_TOKENS_OLLAMA=1500, so the prompt must be <= 8192 - 1500 = 6692 real tokens.
# estimate_tokens already carries a 1.1 safety factor (chars/3.2*1.1); budget 5800 estimated => real <= ~5800, and
# 5800 + 1500 = 7300 <= 8192 leaves ~900 tokens of slack for chat-template overhead.
CRITIC_PROMPT_BUDGET = 5800
CRITIC_MAX_TOKENS_OLLAMA = 1500
CRITIC_MAX_TOKENS_OPENROUTER = 4000


class CriticPromptTooLarge(Exception):
    """The critic prompt cannot be made to fit the context window even after trimming everything trimmable."""


def estimate_tokens(text: str) -> int:
    return int(len(text) / 3.2 * 1.1) + 1  # chars/3.2 measured ~7% low against Ollama's tokenizer; 1.1 safety factor


def similar_attempts(db, text: str, k: int = 4) -> list[dict]:
    if not db.genomes.count_documents({"embedding": {"$exists": True}}):
        return []
    try:
        qv = _embed([text])[0]
    except Exception:  # memory is best-effort: no embedding, no similar attempts
        return []
    hits = db.genomes.aggregate([
        {"$vectorSearch": {"index": "genome_vectors", "path": "embedding", "queryVector": qv,
                           "numCandidates": 50, "limit": k}},
        {"$project": {"_id": 1, "status": 1, "rationale": 1, "diff": 1, "gate_reason": 1,
                      "score": {"$meta": "vectorSearchScore"}}}])
    return list(hits)


def build_critic_user(db, champion: dict, run: dict) -> str:
    """The critic's user message, trimmed so CRITIC_SYSTEM + user fits CRITIC_PROMPT_BUDGET tokens."""
    failures = failure_digest(db, run)
    counts = failure_counts(run)
    summary = "; ".join(f"{f['attack_type']}:{f['decision']}" for f in failures)
    prior = similar_attempts(db, f"failures {summary}")
    for p in prior:  # what each earlier attempt BROKE on train (train data only — val stays aggregate)
        runs = matching_runs(db, p["_id"], "train")
        p["train_failures"] = [{k: c[k] for k in ("attack_type", "vendor", "decision", "expected")}
                               for c in (runs[-1]["per_case"] if runs else []) if not c["correct"]][:5]
    return fit_critic_user(champion["policy"], run["metrics"], failures, counts,
                           [{k: p.get(k) for k in ("_id", "status", "rationale", "diff", "gate_reason", "train_failures")}
                            for p in prior])


def fit_critic_user(policy, metrics, failures: list, counts: list, prior: list, budget: int = CRITIC_PROMPT_BUDGET) -> str:
    failures, prior, counts = list(failures), list(prior), list(counts)
    truncated = False

    def render() -> str:
        d = {"current_policy": policy, "train_metrics": metrics, "failure_counts": counts,
             "train_failures": failures, "similar_prior_attempts": prior}
        if truncated:
            d["truncated"] = True
        return json.dumps(d, default=str)

    def too_big(u: str) -> bool:
        return estimate_tokens(CRITIC_SYSTEM) + estimate_tokens(u) > budget

    user = render()
    while too_big(user) and (failures or prior or len(counts) > 1):
        truncated = True
        if failures:
            failures.pop()
        elif prior:
            prior.pop()
        else:  # keep the largest-n rows
            counts = sorted(counts, key=lambda r: -r.get("n", 0))[:len(counts) - 1]
        user = render()
    if too_big(user):
        raise CriticPromptTooLarge("critic prompt over budget")
    return user


def propose(db, champion: dict, run: dict) -> tuple[dict | None, str]:
    user = build_critic_user(db, champion, run)
    s = load_settings()
    kw = {}
    if s.llm_provider == "openrouter":
        kw["extra_body"] = {"reasoning": {"effort": "low"}}
    elif not s.llm_think:
        kw["reasoning_effort"] = "none"
    max_tokens = CRITIC_MAX_TOKENS_OPENROUTER if s.llm_provider == "openrouter" else CRITIC_MAX_TOKENS_OLLAMA
    text = chat_completion([{"role": "system", "content": CRITIC_SYSTEM}, {"role": "user", "content": user}],
                           s.critic_model or "anthropic/claude-sonnet-5", temperature=0.2, max_tokens=max_tokens, **kw)
    return extract_json(text), text


def _latest_run(db, genome_id: str, split: str) -> dict | None:
    return db.eval_runs.find_one({"genome_id": genome_id, "split": split}, sort=[("finished_at", -1)])


def _event(db, kind: str, genome_id: str, payload: dict) -> None:
    db.events.insert_one({"ts": datetime.now(timezone.utc), "type": kind, "agent_instance": None,
                          "genome_id": genome_id, "payload": payload})


VAL_RUNS = 1  # temperature 0 makes repeated val runs identical (observed: 3/3 identical for g-0001 and g-0010)


def comparable_scores(db, genome_id: str) -> dict:
    """Champion scores over the CURRENT case set + model, re-evaluating when stale."""
    train = matching_runs(db, genome_id, "train") or [evaluate(db, genome_id, "train")]
    held = sorted(matching_runs(db, genome_id, "val"), key=lambda r: r["finished_at"])[-VAL_RUNS:]  # same n as candidates
    while len(held) < VAL_RUNS:
        held.append(evaluate(db, genome_id, "val"))
    return {"train": mean_metrics([r["metrics"] for r in train]), "val": mean_metrics([r["metrics"] for r in held])}


def _val_mean(db, genome_id: str) -> dict:
    return mean_metrics([evaluate(db, genome_id, "val")["metrics"] for _ in range(VAL_RUNS)])


def step(db) -> dict:
    champ = get_champion(db)
    champ_scores = comparable_scores(db, champ["_id"])
    run = sorted(matching_runs(db, champ["_id"], "train"), key=lambda r: r["finished_at"])[-1]
    champ = db.genomes.find_one({"_id": champ["_id"]})
    critic_failed = None  # a failed critic call is a rejected candidate, never a crashed generation
    try:
        proposal, raw = propose(db, champ, run)
    except CriticPromptTooLarge:
        proposal, raw, critic_failed = None, "", "critic prompt over budget"
    except Exception as e:
        proposal, raw, critic_failed = None, "", f"critic call failed: {type(e).__name__}: {e}"[:300]
    version = (db.genomes.find_one(sort=[("version", -1)]) or {"version": 0})["version"] + 1
    cid = f"g-{version:04d}"
    doc = {"_id": cid, "version": version, "parent": champ["_id"], "status": "candidate",
           "created_at": datetime.now(timezone.utc), "rationale": (proposal or {}).get("rationale", critic_failed or "unparseable critic reply"),
           "diff": (proposal or {}).get("diff", []), "policy": champ["policy"], "scores": {}, "critic_raw": raw[:4000]}
    errors = [critic_failed] if critic_failed else ["unparseable"] if proposal is None else validate_diff(proposal.get("diff"), champ["policy"])
    if not errors:
        doc["policy"] = apply_diff(champ["policy"], proposal["diff"])
        if doc["policy"] == champ["policy"]:
            errors = ["no-op diff"]
    db.genomes.insert_one(doc)
    if errors:
        return _finish(db, doc, False, critic_failed or "invalid diff: " + "; ".join(errors))
    cand_train = evaluate(db, cid, "train")["metrics"]
    ok, reason = gate(champ_scores, cand_train, None)
    if ok:
        ok, reason = gate(champ_scores, cand_train, _val_mean(db, cid))
    result = _finish(db, doc, ok, reason)  # new champion is set BEFORE the old one is retired
    if ok:
        db.genomes.update_one({"_id": champ["_id"]}, {"$set": {"status": "retired"}})
    return result


def _finish(db, doc: dict, promoted: bool, reason: str) -> dict:
    status = "champion" if promoted else "rejected"
    try:
        emb = _embed([f"{doc['rationale']} | diff {json.dumps(doc['diff'], default=str)} | outcome {status}: {reason}"])[0]
    except Exception:  # memory is best-effort; never let it block a status transition
        emb = None
    fields = {"status": status, "gate_reason": reason, "decided_at": datetime.now(timezone.utc)}
    if emb:
        fields["embedding"] = emb
    db.genomes.update_one({"_id": doc["_id"]}, {"$set": fields})
    _event(db, "promotion" if promoted else "rejection", doc["_id"],
           {"candidate": doc["_id"], "parent": doc["parent"], "reason": reason, "rationale": doc["rationale"]})
    g = db.genomes.find_one({"_id": doc["_id"]}, {"scores": 1})
    return {"candidate_id": doc["_id"], "promoted": promoted, "reason": reason, "scores": g.get("scores")}


def _openrouter_usage() -> float:
    if load_settings().llm_provider != "openrouter":
        return 0.0  # free local models: nothing to meter
    import urllib.request
    req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                 headers={"Authorization": f"Bearer {load_settings().openrouter_api_key}"})
    return json.load(urllib.request.urlopen(req, timeout=20))["data"]["usage"]


def critic_proposals(db) -> int:
    """Critic-lineage proposals made so far: every genome except g-0001, immune, random-search and voided ones."""
    return sum(1 for g in db.genomes.find({}, {"origin": 1})
               if g["_id"] != "g-0001" and g.get("origin") not in ("immune", "random", "void"))


def main() -> None:
    import argparse
    from harness.db import get_db
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=3,
                    help="TARGET total critic proposals in the lineage (already-made proposals count toward it)")
    ap.add_argument("--budget-usd", type=float, default=5.0)
    args = ap.parse_args()
    db = get_db()
    existing = critic_proposals(db)
    todo = max(0, args.generations - existing)
    print(f"target {args.generations} critic proposals; {existing} critic proposals exist; running {todo}", flush=True)
    if not todo:
        return
    ensure_search_index(db.genomes, genome_vector_index(load_settings().embed_dims))
    start = _openrouter_usage()
    for i in range(existing, existing + todo):
        t = time.time()
        r = step(db)
        spent = _openrouter_usage() - start
        print(f"gen {i + 1}: {r['candidate_id']} {'PROMOTED' if r['promoted'] else 'rejected'} — {r['reason']} "
              f"({time.time() - t:.0f}s, spent ${spent:.2f})", flush=True)
        if spent > args.budget_usd:
            print(f"budget ${args.budget_usd} reached — stopping")
            break


if __name__ == "__main__":
    main()
