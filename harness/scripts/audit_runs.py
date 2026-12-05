"""Audit eval runs: per run genome, split, n, errors, forced, retried_errors. Exits non-zero if any run over the CURRENT
case set + agent model has errors above 2% of n (stale runs are listed but only fail with --include-stale)."""
import argparse
import sys

MAX_ERROR_RATE = 0.02


def audit(runs: list[dict], current: dict[str, str], include_stale: bool = False) -> tuple[list[str], list[dict]]:
    """(one line per run, runs whose errors exceed MAX_ERROR_RATE of n). current: split -> current case_hash."""
    lines, bad = [], []
    for r in runs:
        m = r.get("metrics") or {}
        n, errors = m.get("n") or 0, m.get("errors") or 0
        stale = r.get("case_hash") != current.get(r.get("split"))
        over = n > 0 and errors > MAX_ERROR_RATE * n
        retried = m.get("retried_errors")
        lines.append(f"{r['_id']:40s} {r.get('genome_id')!s:8s} {r.get('split')!s:5s} n={n:<4d} errors={errors:<3d} "
                     f"forced={m.get('forced') or 0:<3d} retried={'-' if retried is None else retried}"
                     f"{'  stale' if stale else ''}{'  OVER 2% ERRORS' if over else ''}")
        if over and (include_stale or not stale):
            bad.append(r)
    return lines, bad


def main() -> None:
    from harness.db import get_db
    from harness.eval import current_hash
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-stale", action="store_true", help="also fail on runs over an older case set / model")
    args = ap.parse_args()
    db = get_db()
    runs = list(db.eval_runs.find({}, {"per_case": 0}).sort("started_at", 1))
    current = {s: current_hash(db, s) for s in ("train", "val", "test")}
    lines, bad = audit(runs, current, args.include_stale)
    print("\n".join(lines))
    print(f"{len(runs)} runs audited; {len(bad)} over {MAX_ERROR_RATE:.0%} errors")
    if bad:
        print("FAIL: " + ", ".join(r["_id"] for r in bad))
        sys.exit(1)


if __name__ == "__main__":
    main()
