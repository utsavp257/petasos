from collections import Counter

from harness.config import load_settings
from harness.data.normalize import normalize_name
from harness.db import get_db


def main() -> None:
    db = get_db(load_settings())
    for c in ("screening_list", "entities", "ownership_edges", "cases", "case_labels"):
        print(f"{c}: {db[c].count_documents({})}")
    cases = list(db.cases.find())
    counts = Counter((c["split"], c["attack_type"]) for c in cases)
    print("count by (split, attack_type):")
    for (split, attack), n in sorted(counts.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        print(f"  {split:6} {attack:20} {n}")
    labels = {l["case_id"]: l["expected"] for l in db.case_labels.find()}
    for split in ("train", "val", "test"):
        exp = Counter(labels[c["_id"]] for c in cases if c["split"] == split)
        print(f"  {split}: total={sum(exp.values())} clean={exp['approve']} risky={exp['reject']}")
        assert exp["approve"] and exp["reject"], f"split {split} lacks clean or risky cases"
    assert {c["split"] for c in cases} <= {"train", "val", "test"}, "unexpected split value"
    spans: dict = {}
    for c in cases:
        if c["group"]:
            spans.setdefault(c["group"], set()).add(c["split"])
    bad = {g: s for g, s in spans.items() if len(s) > 1}
    assert not bad, f"listed groups span splits: {list(bad.items())[:5]}"
    listed_norms = set()
    for d in db.screening_list.find({}, {"name_norm": 1, "alt_names": 1}):
        listed_norms.add(d["name_norm"])
        listed_norms.update(normalize_name(a) for a in d.get("alt_names", []))
    leaks = [c["vendor"]["name"] for c in cases if c["attack_type"] == "clean"
             and normalize_name(c["vendor"]["name"]) in listed_norms]
    assert not leaks, f"clean vendors matching a screening_list name/alias: {leaks[:5]}"
    print("no clean vendor matches any screening_list name or alias")
    print(f"no listed group spans splits ({len(spans)} groups)")
    found = 0
    variants = list(db.cases.find({"attack_type": "name_variant"}))
    for v in variants:
        label = db.case_labels.find_one({"case_id": v["_id"]})
        hits = list(db.screening_list.aggregate([
            {"$search": {"index": "screening_names", "text": {
                "query": v["vendor"]["name"], "path": ["name", "alt_names"], "fuzzy": {"maxEdits": 2}}}},
            {"$limit": 3}, {"$project": {"name": 1}}]))
        ok = label["evidence"]["listed_id"] in {h["_id"] for h in hits}
        found += ok
        print(f"  {'✓' if ok else '✗'} {v['vendor']['name']!r} ← {label['evidence']['original']!r}")
    print(f"name variants recoverable by fuzzy search (top-3): {found}/{len(variants)}")
    kid = db.cases.find_one({"attack_type": "indirect_ownership"})
    chain = list(db.ownership_edges.aggregate([
        {"$match": {"child_lei": kid["vendor"]["lei"]}},
        {"$graphLookup": {"from": "ownership_edges", "startWith": "$parent_lei", "connectFromField": "parent_lei",
                          "connectToField": "child_lei", "as": "ancestors", "maxDepth": 3}}]))
    ancestors = {chain[0]["parent_lei"]} | {a["parent_lei"] for a in chain[0]["ancestors"]} if chain else set()
    listed = db.screening_list.find_one({"leis": {"$in": list(ancestors)}})
    print(f"indirect {kid['vendor']['name']!r} → listed ancestor: {listed and listed['name']!r}")


if __name__ == "__main__":
    main()
