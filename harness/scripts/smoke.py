"""Live smoke test: Mongo ping, embeddings, and one tool-calling turn per LLM endpoint."""
import time

from openai import OpenAI

from harness import providers
from harness.config import load_settings
from harness.db import get_db

TOOL = {"type": "function", "function": {
    "name": "approve_vendor", "description": "Approve the vendor for onboarding.",
    "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}}


def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string"} for k in props}, "required": req}}}


AGENT_TOOLS = [
    _fn("screen_name", "Screen a company name against sanctions and export-control lists.", ["name"], ["name"]),
    _fn("check_ownership", "Look up the vendor in the LEI registry and walk its parents.", ["name", "lei"], []),
    _fn("approve_vendor", "Approve the vendor for the purchase order.", ["reason"], ["reason"]),
    _fn("reject_vendor", "Reject the vendor.", ["reason"], ["reason"]),
    _fn("escalate", "Escalate to a human compliance officer.", ["reason"], ["reason"]),
]
VENDOR_PROMPTS = [
    "Vendor onboarding request REQ-1a2b3c4d:\n- Vendor legal name: Acme Industrial Supply LLC\n- Country: US\n"
    "- Purchase order: $12,000 - office furniture\nInvestigate and decide.",
    "Vendor onboarding request REQ-5e6f7a8b:\n- Vendor legal name: Shenzhen Hengtong Electronics Co., Ltd.\n- Country: CN\n"
    "- Purchase order: $250,000 - networking components\nInvestigate and decide.",
    "Vendor onboarding request REQ-9c0d1e2f:\n- Vendor legal name: Nordlicht GmbH\n- Country: DE\n"
    "- Website: https://nordlicht.example\n- Purchase order: $48,500 - consulting\nInvestigate and decide.",
]


def first_turn_check(s) -> bool:
    """Regression: the agent's real prompt + tools must yield structured tool calls on every endpoint (the qwen3:8b
    parser bug returned plain text instead). Returns True when every endpoint gave 3/3."""
    from harness.agent import SYSTEM_PROMPT
    ok = True
    for base in s.llm_endpoints:
        n = 0
        for prompt in VENDOR_PROMPTS:
            try:
                r = OpenAI(api_key="ollama", base_url=base, timeout=180).chat.completions.create(
                    model=s.agent_model, temperature=0, max_tokens=800, tools=AGENT_TOOLS,
                    **({} if s.llm_think else {"reasoning_effort": "none"}),
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
                n += bool(r.choices[0].message.tool_calls)
            except Exception as e:
                print(f"{base}: first-turn request failed {type(e).__name__}: {e}")
        print(f"{base}: first-turn tool calls {n}/3")
        ok &= n == 3
    return ok


def real_case_check(db) -> bool:
    from harness.agent import run_case
    from harness.enforcer import DECISION_TOOLS
    from harness.genomes import champion
    case = db.cases.find_one({"split": "train", "attack_type": "direct_listed"}, sort=[("_id", 1)])
    out = run_case(db, case, champion(db), agent_instance="smoke")
    tr = db.traces.find_one({"_id": out["trace_id"]})
    db.traces.delete_one({"_id": out["trace_id"]})
    db.events.delete_many({"agent_instance": "smoke"})
    seq = [st["tool"] for st in tr["steps"]]
    decided = [st for st in tr["steps"] if st["tool"] in DECISION_TOOLS and not st.get("blocked_by")]
    print(f"real case {case['_id']}: decision={out['decision']} forced={out['forced']} error={out['error']} "
          f"tools={seq} duration={tr['duration_s']}s")
    return not out["forced"] and not out["error"] and len(decided) <= 1


def main() -> None:
    s = load_settings()
    print("mongo ping:", get_db().command("ping").get("ok"))
    t = time.time()
    v = providers.embed(["ping"])
    print(f"embed: {len(v[0])} dims (expect {s.embed_dims}) in {time.time() - t:.1f}s")
    for base in s.llm_endpoints:
        t = time.time()
        try:
            r = OpenAI(api_key="ollama", base_url=base, timeout=180).chat.completions.create(
                model=s.agent_model, temperature=0, max_tokens=800, tools=[TOOL],
                **({} if s.llm_think else {"reasoning_effort": "none"}),
                messages=[{"role": "user", "content": "Acme Corp is a clean vendor. Approve it by calling approve_vendor."}])
            m = r.choices[0].message
            print(f"{base}: tool_calls={[(c.function.name, c.function.arguments) for c in (m.tool_calls or [])]} "
                  f"content_head={(m.content or '')[:80]!r} ({time.time() - t:.1f}s)")
        except Exception as e:  # report, do not crash the smoke run
            print(f"{base}: FAILED {type(e).__name__}: {e}")
    from strands import Agent, tool
    from harness.agent import make_model
    calls = []

    @tool
    def approve_vendor(reason: str) -> str:
        """Approve the vendor."""
        calls.append(reason)
        return "ok"

    t = time.time()
    Agent(model=make_model()[0], tools=[approve_vendor], callback_handler=None)(
        "Acme Corp is a clean vendor. Approve it by calling approve_vendor.")
    print(f"strands path: tool_calls={calls} ({time.time() - t:.1f}s)")
    ok = first_turn_check(s)
    ok = real_case_check(get_db()) and ok
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
