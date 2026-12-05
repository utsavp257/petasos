"""Plots from the DB (evolution) and results/final.json (test comparison). Pure reporting; never evaluates.

Only runs over the CURRENT case set + agent model (matching_runs) are plotted; stale runs are ignored.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from harness.eval import matching_runs, mean_metrics  # noqa: E402

VAL_RUNS = 1  # same as evolve.VAL_RUNS (kept local to avoid importing the LLM stack for plotting)
RESULTS = Path(__file__).resolve().parent.parent / "results"
J_DEF = "J = catch rate - 10 * max(0, false-block rate - 0.05)"
COLORS = {"critic": "#1f77b4", "random": "#d95f02"}
PROMOTED = {"critic": ("champion", "retired"), "random": ("rs_champion", "rs_retired")}


def _j(runs: list[dict]) -> float | None:
    return mean_metrics([r["metrics"] for r in runs])["objective"] if runs else None


def _train_j(db, gid: str) -> float | None:
    return _j(matching_runs(db, gid, "train"))


def _val_runs(db, gid: str) -> list[dict]:
    return sorted(matching_runs(db, gid, "val"), key=lambda r: r["finished_at"])


def lineage_points(db, kind: str) -> list[dict]:
    """One row per generation (0 = g-0001): train_j, val_j (None when never reached), promoted, and the champion's
    train/val J after that generation, computed as the gate does (train mean; latest VAL_RUNS val runs)."""
    genomes = sorted(db.genomes.find({}), key=lambda g: g["version"])
    base = next((g for g in genomes if g["_id"] == "g-0001"), None)
    if base is None:
        return []
    cands = [g for g in genomes if g["_id"] != "g-0001" and g.get("origin") not in ("immune", "void")
             and (g.get("origin") == "random") == (kind == "random")]
    out, champ = [], base["_id"]
    for gen, g in enumerate([base] + cands):
        promoted = g is not base and g["status"] in PROMOTED[kind]
        if promoted:
            champ = g["_id"]
        vals = _val_runs(db, g["_id"])
        out.append({"gen": gen, "genome_id": g["_id"], "train_j": _train_j(db, g["_id"]),
                    "val_j": _j(vals[-VAL_RUNS:]) if g is base or promoted else _j(vals),
                    "promoted": promoted or g is base, "invalid": g is not base and not matching_runs(db, g["_id"], "train"),
                    "champ_train": _train_j(db, champ), "champ_val": _j(_val_runs(db, champ)[-VAL_RUNS:]),
                    "gate_reason": g.get("gate_reason")})
    return out


def budget_counts(points: list[dict]) -> dict:
    cands = [p for p in points if p["gen"] > 0]
    return {"proposals": len(cands), "valid": sum(not p["invalid"] for p in cands),
            "reached_val": sum(p["val_j"] is not None for p in cands), "promotions": sum(p["promoted"] for p in cands)}


def _draw(ax, pts, key, champ_key, color, label):
    xs = [p["gen"] for p in pts if p[champ_key] is not None]
    ax.step(xs, [p[champ_key] for p in pts if p[champ_key] is not None], where="post", color=color, lw=2,
            label=f"{label} champion")
    rej = [p for p in pts if p["gen"] > 0 and not p["promoted"] and p[key] is not None]
    ax.scatter([p["gen"] for p in rej], [p[key] for p in rej], color=color, alpha=0.3, s=28, label=f"{label} rejected")
    return rej


def plot_evolution(db, path: Path) -> bool:
    fig, (top, bot) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    lineages = {k: lineage_points(db, k) for k in ("critic", "random")}
    drawn = any(len(p) > 1 for p in lineages.values())
    if not drawn:
        top.text(0.5, 0.5, "no data yet" if not any(lineages.values()) else "no candidates yet", ha="center",
                 va="center", transform=top.transAxes, color="gray")
    for kind, pts in lineages.items():
        if len(pts) < 2:
            continue
        label, c = ("critic" if kind == "critic" else "random search"), COLORS[kind]
        _draw(top, pts, "train_j", "champ_train", c, label)
        inv = [p for p in pts if p["invalid"] and p["gen"] > 0]
        if inv:  # no/invalid diff: nothing was evaluated, mark at the axis floor
            lo = top.get_ylim()[0]
            top.scatter([p["gen"] for p in inv], [lo] * len(inv), marker="x", color=c, s=30, clip_on=False,
                        label=f"{label} invalid/no-op ({len(inv)})")
        _draw(bot, pts, "val_j", "champ_val", c, label)
    if drawn:
        top.legend(loc="best", fontsize=7)
        bot.legend(loc="best", fontsize=7)
    top.set_ylabel("train J (every candidate)")
    bot.set_ylabel("validation J (candidates reaching val)")
    bot.set_xlabel("generation (candidate index in each lineage; 0 = g-0001)")
    fig.suptitle("Policy search: critic vs random", fontsize=12)
    top.set_title(J_DEF + "; champion line = quantity the gate compares", fontsize=8, color="gray")
    for ax in (top, bot):
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return drawn


def _err(pts: list[dict]) -> list[list[float]]:
    return [[max(0, p["point"] - p["lo"]) for p in pts], [max(0, p["hi"] - p["point"]) for p in pts]]


def plot_test(final: dict, path: Path) -> list[str]:
    """Rates panel (catch, false-block) and a J panel, each with 95% bootstrap CI whiskers. Returns the panel y-labels."""
    methods = final["methods"]
    names = list(methods)
    fig, (ax, axj) = plt.subplots(1, 2, figsize=(max(11, 2.4 * len(names)), 5.5), gridspec_kw={"width_ratios": [3, 2]})
    w = 0.38
    for off, metric, label, color in ((-w / 2, "catch_rate", "catch rate", "#1f77b4"),
                                      (w / 2, "false_block_rate", "false-block rate", "#d95f02")):
        pts = [methods[n]["ci"][metric] for n in names]
        xs = [i + off for i in range(len(names))]
        ax.bar(xs, [p["point"] for p in pts], w, color=color, label=label, yerr=_err(pts), capsize=3)
    pts = [methods[n]["ci"]["J"] for n in names]
    axj.bar(range(len(names)), [p["point"] for p in pts], 0.6, color="#7570b3", yerr=_err(pts), capsize=3)
    axj.axhline(0, color="gray", lw=0.8)
    ticks = [n.replace(" (", "\n(").replace(" champion", "\nchampion") for n in names]
    for a in (ax, axj):
        a.set_xticks(range(len(names)))
        a.set_xticklabels(ticks, fontsize=7, rotation=30, ha="right")
        a.grid(axis="y", alpha=0.25)
    ax.set_ylabel("rate on test split")
    ax.set_ylim(0, 1.05)
    ax.set_title("false-block budget 0.05", fontsize=8, color="gray")
    ax.legend(fontsize=8)
    axj.set_ylabel("J on test split")
    axj.set_title(J_DEF, fontsize=8, color="gray")
    fig.suptitle("Test-split comparison (95% bootstrap CI)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [ax.get_ylabel(), axj.get_ylabel()]


def main() -> None:
    from harness.db import get_db
    RESULTS.mkdir(parents=True, exist_ok=True)
    if plot_evolution(get_db(), RESULTS / "evolution.png"):
        print("wrote results/evolution.png")
    else:
        print("wrote results/evolution.png (empty: no data/candidates yet)")
    fp = RESULTS / "final.json"
    if fp.exists():
        plot_test(json.loads(fp.read_text()), RESULTS / "test_comparison.png")
        print("wrote results/test_comparison.png")
    else:
        print("results/final.json missing; run harness.final first (skipping test_comparison.png)")


if __name__ == "__main__":
    main()
