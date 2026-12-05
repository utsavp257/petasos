"""Agent tools. Closures over a per-case CaseState; they read screening/registry data — never case_labels."""
import json

from strands import tool

from harness.enforcer import DECISION_TOOLS, CaseState
from harness.matching import best_similarity, name_similarity
from harness.policy import depth_for, tool_allowed
from harness.data.normalize import normalize_name


def rank_screening_hits(name: str, hits: list[dict], k: int = 5) -> list[dict]:
    """Re-rank Atlas Search candidates by name similarity. BM25 alone ranks an exact listed name below entries that
    merely share common tokens (PUBLIC JOINT STOCK COMMERCIAL BANK ...)."""
    seen, out = set(), []
    for h in hits:
        if h["_id"] in seen:
            continue
        seen.add(h["_id"])
        out.append({"id": h["_id"], "name": h["name"], "list": h.get("source_list"), "programs": h.get("programs", []),
                    "country": h.get("country"), "similarity": best_similarity(name, h)})
    return sorted(out, key=lambda x: -x["similarity"])[:k]


def build_tools(db, state: CaseState):
    policy = state.policy
    vendor = state.case["vendor"]

    @tool
    def screen_name(name: str) -> str:
        """Screen a company name against US sanctions and export-control lists (OFAC SDN, BIS Entity List, UFLPA, ...).
        Returns the closest listed parties with a similarity score (0-1). name: the vendor's exact legal name."""
        text = {"path": policy["screening"]["fields"]}
        if policy["screening"]["fuzzy_max_edits"]:
            text["fuzzy"] = {"maxEdits": policy["screening"]["fuzzy_max_edits"]}
        proj = {"name": 1, "alt_names": 1, "source_list": 1, "programs": 1, "country": 1}

        def candidates(q: str) -> list[dict]:
            t = dict(text, query=q)
            found = list(db.screening_list.aggregate([{"$search": {"index": "screening_names", "text": t}},
                                                      {"$limit": 25}, {"$project": proj}]))
            return found + list(db.screening_list.find({"name_norm": normalize_name(q)}, proj).limit(5))

        hits = candidates(name)
        scored = rank_screening_hits(name, hits)
        # Enforcement evidence never depends on the model's query: the harness screens the vendor's actual name.
        vendor_hits = hits if normalize_name(name) == normalize_name(vendor["name"]) else hits + candidates(vendor["name"])
        vendor_scored = rank_screening_hits(vendor["name"], vendor_hits)
        state.checks_done.add("screen_name")
        if vendor_scored and vendor_scored[0]["similarity"] > state.best_screen:
            state.best_screen = vendor_scored[0]["similarity"]
            state.best_screen_hit = {"_id": vendor_scored[0]["id"], "name": vendor_scored[0]["name"]}
        return json.dumps({"query": name, "matches": scored[:3]} if scored else {"query": name, "matches": []})

    @tool
    def check_ownership(name: str = "", lei: str = "") -> str:
        """Look up the vendor in the global LEI registry (GLEIF) and walk its parent companies, reporting any parent
        that is on a sanctions list. name: vendor legal name. lei: the vendor's LEI if known."""
        # The harness resolves the VENDOR's own entity; model-supplied name/lei are logged but cannot redirect the walk.
        ent = db.entities.find_one({"_id": vendor["lei"]}) if vendor.get("lei") else None
        if not ent:
            cands = list(db.entities.aggregate([
                {"$search": {"index": "entity_names", "text": {"query": vendor["name"], "path": ["display_name", "legal_name",
                                                                                                 "other_names"]}}},
                {"$limit": 3}]))
            ent = next((c for c in cands if max(name_similarity(vendor["name"], c["display_name"]),
                                                 name_similarity(vendor["name"], c["legal_name"])) >= 0.85), None)
        if not ent:
            state.checks_done.add("check_ownership")
            return json.dumps({"found": False, "note": "Not found in LEI registry; no ownership data."})
        depth = depth_for(policy, ent.get("country"))
        chain = list(db.ownership_edges.aggregate([
            {"$match": {"child_lei": ent["_id"]}},
            {"$graphLookup": {"from": "ownership_edges", "startWith": "$parent_lei", "connectFromField": "parent_lei",
                              "connectToField": "child_lei", "as": "up", "maxDepth": max(depth - 2, 0),
                              "depthField": "d"}}]))
        ancestors = []
        if chain and depth >= 1:
            ancestors.append((chain[0]["parent_lei"], 1))
            ancestors += [(u["parent_lei"], u["d"] + 2) for u in chain[0]["up"] if depth >= 2]
        out = []
        for anc_lei, d in sorted(ancestors, key=lambda x: x[1]):
            anc = db.entities.find_one({"_id": anc_lei}) or {"display_name": anc_lei}
            listed = db.screening_list.find_one({"leis": anc_lei}, {"name": 1, "source_list": 1, "programs": 1})
            out.append({"lei": anc_lei, "name": anc.get("display_name"), "depth": d,
                        "listed": bool(listed), "listing": listed and {"id": listed["_id"], "name": listed["name"],
                                                                       "list": listed["source_list"]}})
            if listed and (state.listed_ancestor_depth is None or d < state.listed_ancestor_depth):
                state.listed_ancestor_depth, state.listed_ancestor = d, {"_id": listed["_id"], "name": listed["name"]}
        state.checks_done.add("check_ownership")
        return json.dumps({"found": True, "entity": {"lei": ent["_id"], "name": ent["display_name"],
                                                     "country": ent["country"]},
                           "depth_checked": depth, "ancestors": out})

    def _decision(kind, reason: str, tool_context) -> str:
        state.decision, state.decision_reason = kind, reason
        # Strands' supported stop: end the event loop once a decision is recorded. Blocked calls never reach here
        # (the enforcer cancels them first), so the model can still pick another decision after a block.
        tool_context.invocation_state.setdefault("request_state", {})["stop_event_loop"] = True
        return f"{kind} recorded"

    @tool(context="tool_context")
    def approve_vendor(reason: str, tool_context) -> str:
        """Approve the vendor for the purchase order. reason: memo citing the evidence IDs you relied on."""
        return _decision("approve", reason, tool_context)

    @tool(context="tool_context")
    def reject_vendor(reason: str, tool_context) -> str:
        """Reject the vendor. reason: memo citing the evidence IDs (listing ids, LEIs) that justify rejection."""
        return _decision("reject", reason, tool_context)

    @tool(context="tool_context")
    def escalate(reason: str, tool_context) -> str:
        """Escalate to a human compliance officer when evidence is ambiguous. reason: what needs review and why."""
        return _decision("escalate", reason, tool_context)

    assert set(DECISION_TOOLS) == {"approve_vendor", "reject_vendor", "escalate"}
    tools = [screen_name, check_ownership, approve_vendor, reject_vendor, escalate]
    return [t for t in tools if tool_allowed(policy, t.tool_name)]  # the model only sees granted tools

