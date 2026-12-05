import asyncio

from harness.enforcer import CaseState, PetasosHooks
from harness.tools import build_tools


class _Hook:  # stands in for BeforeToolCallEvent
    def __init__(self, name, args):
        self.tool_use, self.cancel_tool = {"name": name, "input": args}, None


def _policy():
    return {"screening": {"fields": ["name"], "fuzzy_max_edits": 0, "min_score": 0.9}, "decisions": {},
            "ownership": {"block_if_listed_ancestor_within": 2}, "tools": {"allow": ["*"]}}


def _run(tools, name, reason, request_state, state, hooks):
    """Mimic Strands: BeforeToolCall hook, then execute the tool unless cancelled."""
    ev = _Hook(name, {"reason": reason})
    hooks.before(ev)
    if ev.cancel_tool:
        return ev.cancel_tool
    tool = next(t for t in tools if t.tool_name == name)
    use = {"toolUseId": "t1", "name": name, "input": {"reason": reason}}
    inv = {"request_state": request_state, "agent": object()}

    async def go():
        out = None
        async for e in tool.stream(use, inv):
            out = e
        return out
    return asyncio.run(go())


def _setup(**policy_over):
    pol = _policy()
    state = CaseState(case={"vendor": {"name": "Acme"}}, genome_id="g", policy=pol, agent_instance="a")
    return build_tools(None, state), state, PetasosHooks(state)


def test_recorded_decision_sets_stop_flag():
    tools, state, hooks = _setup()
    state.best_screen = 1.0
    rs = {}
    _run(tools, "reject_vendor", "listed csl-1", rs, state, hooks)
    assert state.decision == "reject" and rs.get("stop_event_loop") is True


def test_blocked_decision_does_not_stop_then_other_decision_records():
    tools, state, hooks = _setup()
    state.best_screen, state.best_screen_hit = 1.0, {"_id": "csl-1", "name": "Acme"}
    rs = {}
    out = _run(tools, "approve_vendor", "clean", rs, state, hooks)  # blocked: policy.required_checks / screening
    assert state.decision is None and not rs.get("stop_event_loop") and "BLOCKED" in str(out)
    _run(tools, "reject_vendor", "listed csl-1", rs, state, hooks)
    assert state.decision == "reject" and rs.get("stop_event_loop") is True
