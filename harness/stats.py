"""Bootstrap confidence intervals over cases (same stratified resample applied to every run)."""
import random

from harness.eval import _rates, objective

METRICS = ("catch_rate", "false_block_rate", "J")


def _metric(items: list[dict], metric: str) -> float:
    catch, fb = _rates(items)
    if metric == "catch_rate":
        return catch or 0.0
    if metric == "false_block_rate":
        return fb or 0.0
    return objective({"catch_rate": catch, "false_block_rate": fb})


def _mean_over_runs(runs: list[dict], ids: list[str], metric: str) -> float:
    vals = [_metric([r[i] for i in ids if i in r], metric) for r in runs]
    return sum(vals) / len(vals) if vals else 0.0


def bootstrap_ci(per_case_runs: list[list[dict]], metric: str, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(point estimate, 2.5th pct, 97.5th pct), percentiles unclamped.

    Risky and clean case_ids are resampled separately with replacement (class counts fixed, so rates stay defined
    whenever the class exists); every run sees the same resample. A single-class set yields 0 for the undefined rate.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    runs = [{c["case_id"]: c for c in run} for run in per_case_runs]
    risky, clean = _strata(runs)
    point = _mean_over_runs(runs, risky + clean, metric)
    if not risky and not clean:
        return point, point, point
    rng = random.Random(seed)
    boots = sorted(_mean_over_runs(runs, _resample(rng, risky, clean), metric) for _ in range(n))
    return point, *_pct(boots, n)


def _strata(runs: list[dict]) -> tuple[list[str], list[str]]:
    first = {}
    for r in runs:
        for i, c in r.items():
            first.setdefault(i, c)
    return (sorted(i for i, c in first.items() if c["expected"] != "approve"),
            sorted(i for i, c in first.items() if c["expected"] == "approve"))


def _resample(rng: random.Random, risky: list[str], clean: list[str]) -> list[str]:
    return rng.choices(risky, k=len(risky)) + rng.choices(clean, k=len(clean))


def _pct(boots: list[float], n: int) -> tuple[float, float]:
    return boots[int(0.025 * (n - 1))], boots[int(round(0.975 * (n - 1)))]


def bootstrap_diff_ci(runs_a: list[list[dict]], runs_b: list[list[dict]], metric: str, n: int = 1000,
                      seed: int = 0) -> tuple[float, float, float]:
    """Paired difference (metric(A) - metric(B), 2.5th pct, 97.5th pct), each side averaged over its own runs.

    Each iteration draws ONE stratified resample of case_ids (risky and clean separately, as bootstrap_ci) and scores
    both methods on it, so per-case agreement between A and B cancels instead of adding variance.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    a = [{c["case_id"]: c for c in run} for run in runs_a]
    b = [{c["case_id"]: c for c in run} for run in runs_b]
    risky, clean = _strata(a + b)

    def diff(ids: list[str]) -> float:
        # rounded: equal means over different run counts can differ by float noise (A == B must give exactly 0)
        return round(_mean_over_runs(a, ids, metric) - _mean_over_runs(b, ids, metric), 12) + 0.0

    point = diff(risky + clean)
    if not risky and not clean:
        return point, point, point
    rng = random.Random(seed)
    boots = sorted(diff(_resample(rng, risky, clean)) for _ in range(n))
    return point, *_pct(boots, n)
