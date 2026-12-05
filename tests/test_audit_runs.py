from harness.scripts.audit_runs import audit


def _run(gid, split, n, errors, forced=0, retried=None, h="h-cur"):
    m = {"n": n, "errors": errors, "forced": forced}
    if retried is not None:
        m["retried_errors"] = retried
    return {"_id": f"run-{gid}-{split}", "genome_id": gid, "split": split, "case_hash": h, "metrics": m}


def test_audit_flags_runs_over_two_percent_errors():
    runs = [_run("g-0001", "train", 100, 2, 3, 4), _run("g-0002", "val", 50, 2, 0, 2)]
    lines, bad = audit(runs, {"train": "h-cur", "val": "h-cur"})
    assert [r["_id"] for r in bad] == ["run-g-0002-val"]  # 2/50 = 4% > 2%; 2/100 = 2% is not over
    assert len(lines) == 2 and "g-0001" in lines[0] and "retried=4" in lines[0] and "forced=3" in lines[0]


def test_audit_reports_but_does_not_fail_on_stale_runs():
    runs = [_run("g-0001", "train", 10, 5, h="h-old"), _run("g-0001", "train", 10, 0)]
    lines, bad = audit(runs, {"train": "h-cur"})
    assert bad == [] and "stale" in lines[0] and "retried=-" in lines[0]
    lines, bad = audit(runs, {"train": "h-cur"}, include_stale=True)
    assert len(bad) == 1
