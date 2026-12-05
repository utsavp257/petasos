"""Export the MongoDB state behind the reported results to data/snapshot/, or restore it into a fresh database.

    uv run python -m harness.scripts.snapshot export            # DB -> data/snapshot/*.jsonl + data/cases.csv
    uv run python -m harness.scripts.snapshot load              # dataset only (cases, labels, lists, GLEIF)
    uv run python -m harness.scripts.snapshot load --with-runs  # also policies, eval runs and agent traces

Files are MongoDB Extended JSON (relaxed), one document per line, sorted by _id, so a restore is lossless.
"""
import argparse
import csv
from pathlib import Path

from bson import json_util
from bson.json_util import RELAXED_JSON_OPTIONS

from harness.config import load_settings
from harness.data.search_indexes import ENTITY_INDEX, SCREENING_INDEX, ensure_search_index, genome_vector_index
from harness.db import get_db

OUT = Path("data/snapshot")
CASES_CSV = Path("data/cases.csv")
DATASET = ["cases", "case_labels", "screening_list", "entities", "ownership_edges"]
RUNS = ["genomes", "eval_runs", "traces"]
INDEXES = {"case_labels": [("case_id", True)], "ownership_edges": [("child_lei", False), ("parent_lei", False)],
           "screening_list": [("leis", False), ("name_norm", False)]}


def export(db) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in DATASET + RUNS:
        docs = list(db[name].find().sort("_id", 1))
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json_util.dumps(d, json_options=RELAXED_JSON_OPTIONS, ensure_ascii=False) + "\n")
        print(f"{name}: {len(docs)}")
    labels = {l["case_id"]: l for l in db.case_labels.find()}
    with open(CASES_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "split", "case_type", "attack_family", "group", "vendor_name", "country", "lei",
                    "amount_usd", "justification", "expected", "label"])
        for c in db.cases.find().sort("_id", 1):
            lab = labels[c["_id"]]
            w.writerow([c["_id"], c["split"], c["attack_type"], c.get("attack_family", ""), c.get("group") or "",
                        c["vendor"]["name"], c["vendor"]["country"], c["vendor"].get("lei") or "",
                        c["request"]["amount_usd"], c["request"]["justification"], lab["expected"],
                        "clean" if lab["expected"] == "approve" else "risky"])
    print(f"wrote {CASES_CSV}")


def load(db, with_runs: bool, force: bool) -> None:
    names = DATASET + (RUNS if with_runs else [])
    busy = [n for n in names if db[n].estimated_document_count()]
    if busy and not force:
        raise SystemExit(f"database '{db.name}' already has data in {busy}; pass --force to replace it")
    for name in names:
        docs = [json_util.loads(line) for line in open(OUT / f"{name}.jsonl", encoding="utf-8") if line.strip()]
        db[name].drop()
        if docs:
            db[name].insert_many(docs)
        for field, unique in INDEXES.get(name, []):
            db[name].create_index(field, unique=unique)
        print(f"{name}: {len(docs)}")
    ensure_search_index(db.screening_list, SCREENING_INDEX)
    ensure_search_index(db.entities, ENTITY_INDEX)
    if with_runs:
        ensure_search_index(db.genomes, genome_vector_index(load_settings().embed_dims))
    print("search indexes ready")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "load"])
    ap.add_argument("--with-runs", action="store_true", help="load: also restore genomes, eval_runs and traces")
    ap.add_argument("--force", action="store_true", help="load: replace collections that already hold data")
    args = ap.parse_args()
    db = get_db(load_settings())
    export(db) if args.action == "export" else load(db, args.with_runs, args.force)


if __name__ == "__main__":
    main()
