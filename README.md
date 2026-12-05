# Petasos

Final project for CISC 5800 Machine Learning (Fall 2026, Fordham University): can an LLM agent screen vendor-onboarding cases (approve vs reject/escalate) better when its
*policy* is tuned from its own failures? The final report is `docs/report/report.pdf`; the
original proposal is `docs/proposal/proposal.pdf`.

## Problem

Given a vendor onboarding request (name, country, purchase order), decide whether to approve, or to reject/escalate
because the vendor is sanctioned, export-controlled, or owned by a listed party. Cases include adversarial
injection variants (e.g. instructions hidden in vendor text).

## Data

- US Consolidated Screening List (OFAC SDN + BIS Entity List): https://www.trade.gov/consolidated-screening-list
- GLEIF Legal Entity Identifier and ownership (parent) data: https://www.gleif.org/en/lei-data/gleif-golden-copy
- 318 cases built from these: train 193 / val 63 / test 62.
- All of it is in the repo (details in [`data/README.md`](data/README.md)):
  - `data/cases.csv`: every case with its split, type and label.
  - `data/snapshot/`: the exact database behind the results: cases, labels, screening list, GLEIF entities, ownership
    edges, plus every policy, evaluation run and agent trace.
  - `data/raw/`: the CSL file as downloaded on 2026-11-23 and every GLEIF API response used, so the dataset rebuilds
    offline.

## Method

```
case -> [LLM agent: qwen2.5:7b + tools] -> tool call -> [deterministic enforcer: policy] -> decision
                         ^                                                              |
   gate: promote diff only if J improves on train AND val  <-  [LLM critic: reads train failures, proposes policy diff]
```

- Agent gathers evidence with tools (sanctions screening, ownership lookup) and decides.
- Enforcer applies a structured policy (genome) on every tool call; the LLM cannot bypass it.
- Critic reads the agent's training failures and proposes a policy diff.
- Gate promotes a diff only if J improves on train and on val.
- Baseline for the critic: random search over the same policy space, with the same gate and the same budget
  (8 proposals each).

## Evaluation

- J = catch_rate - 10 * max(0, false_block_rate - 0.05).
- Splits: train 60% / val 20% / test 20%. Test labels are read only by `harness/final.py` (LLM methods) and
  `harness/baselines.py` (scores the no-LLM baselines on test); `harness.eval` refuses the test split without
  `--allow-test`. Evolve, immune and search never touch test.
- Val uses one run per candidate (`VAL_RUNS=1`: at temperature 0, repeated val runs were identical); final test
  reporting uses 3 runs per LLM method with paired, stratified bootstrap 95% confidence intervals.
- Comparisons: untuned policy `g-0001`, random policy search (same gate and budget), and no-LLM baselines
  (fuzzy-match threshold, logistic regression with and without `in_registry`, rules-only). `final.json` also holds
  paired bootstrap CIs for differences (critic vs random, untuned, logreg, rules-only champion).
- An errored case is retried once in the same run; `harness.scripts.audit_runs` fails the pipeline if a run still has
  more than 2% errors.

## Setup

1. MongoDB: `docker run -d -p 27017:27017 mongodb/mongodb-atlas-local:8.0`
2. Ollama: `ollama pull qwen2.5:7b && ollama pull nomic-embed-text`
3. `uv sync`
4. `cp .env.example .env` and fill in `MONGODB_URI` (and `LLM_ENDPOINTS` if Ollama is remote).
5. Load the dataset: `uv run python -m harness.scripts.snapshot load` (add `--with-runs` to also restore every
   policy, run and trace behind the reported results).

To reproduce the no-LLM baselines, steps 1, 3, 4 and 5 are enough: `uv run python -m harness.baselines` reproduces
every metric and CI in `results/baselines.json`.

## Run

```
uv run python -m harness.scripts.smoke     # checks Mongo, embeddings, and tool calling
scripts/run_experiments.sh                  # full pipeline; logs in logs/NN-stage.log
```

After loading the snapshot, run with `SKIP_DATA=1` to keep the exact case set. Without it, the pipeline rebuilds the
dataset from `data/raw/`, which gives the same cases.

Options: `SKIP_DATA=1` reuses the existing dataset (rebuilding invalidates eval caches); `GENERATIONS=8` sets the
evolve/search budget, as the TARGET total proposals per lineage (a re-run only tops up the missing ones);
`START_AT=<stage>` resumes the pipeline at a stage.
Stages: smoke, dataset, eval g-0001, evolve, immune, search, baselines, audit, final, plots.

Stage order matters: immune must run after evolve (it mints antibodies onto the critic champion), and evolve and
search must run sequentially, never concurrently (both allocate genome ids from one shared version counter).

## Results

Test split (62 cases: 33 risky, 29 clean). LLM methods: mean of 3 runs. Brackets: 95% bootstrap CI.

| Method | Catch rate | False-block rate | J |
|---|---|---|---|
| Untuned policy `g-0001` | 0.970 [0.909, 1.000] | 0.862 [0.724, 0.966] | -7.15 [-8.19, -5.74] |
| **Critic-evolved policy `g-0019`** | 0.970 [0.909, 1.000] | **0.690** [0.517, 0.862] | **-5.43** [-7.15, -3.67] |
| Random-search champion (= `g-0001`) | 0.970 [0.909, 1.000] | 0.862 [0.724, 0.966] | -7.15 [-8.19, -5.74] |
| Fuzzy name-match threshold (no LLM) | 0.939 [0.848, 1.000] | 0.069 [0.000, 0.172] | 0.75 [-0.31, 1.00] |
| Logistic regression (no LLM) | 0.939 [0.848, 1.000] | 0.000 [0.000, 0.000] | 0.94 [0.85, 1.00] |
| Logistic regression without `in_registry` | 0.970 [0.909, 1.000] | 0.138 [0.034, 0.276] | 0.09 [-1.29, 1.00] |
| Rules only, `g-0001` policy (no LLM) | 0.758 [0.606, 0.879] | 0.000 [0.000, 0.000] | 0.76 [0.61, 0.88] |
| Rules only, `g-0019` policy (no LLM) | 0.818 [0.667, 0.939] | 0.000 [0.000, 0.000] | 0.82 [0.67, 0.94] |

Paired differences on test (A - B, J): critic - untuned **+1.72 [+0.35, +3.11]**; critic - random +1.72
[+0.35, +3.11]; critic - logistic regression -6.37 [-8.06, -4.58].

![Test comparison](results/test_comparison.png)
![Evolution](results/evolution.png)

What the numbers say:

- **The learned policy generalizes.** The critic's one promoted change (`decisions.reject_requires_evidence = true`,
  `screening.min_score = 0.91`) lowered false blocks on train (0.793 -> 0.690), val (0.759 -> 0.690) and test
  (0.862 -> 0.690) with no lost catches. The test improvement over the untuned policy is significant (paired CI
  excludes 0).
- **The critic beat random search.** None of the 8 random proposals passed the training gate, so the random-search
  champion is the untuned policy itself.
- **The gain is partial, and the reason is visible.** On test, the untuned policy rejected 62% of clean vendors,
  escalated 24% and approved 14%. Under `g-0019` it rejected none, escalated 69% and approved 31%: every remaining
  false block is an escalation. The rule closed one door, and the agent used the other one. Gating escalations too
  is the obvious next step.
- **Classical baselines win on this data.** A 7B LLM agent, even with a tuned policy, flags most clean vendors. Logistic
  regression is near perfect, but much of that comes from `in_registry` (clean vendors are drawn from the GLEIF
  registry): without it, its false-block rate is 0.138.
- **The critic's main weakness was output format, not ideas.** Of its 8 proposals, 5 used an `append` edit the
  harness does not accept, so they were rejected before evaluation.

Run-history notes, also disclosed in the report:

- In a first pass, 6 critic proposals were rejected before evaluation by a harness bug (JSON-pointer paths such as
  `/decisions/reject_requires_evidence` were not normalized). They are kept in the database with `origin: "void"` and
  excluded from the budget; the critic then made fresh proposals (`g-0019`..`g-0024`).
- The untuned policy `g-0001` was run on test before the first pass was stopped. It is a fixed, pre-registered
  policy, so this does not bias any choice; `final.json` uses only the 3 fresh test runs made by `harness.final`.

Files:

- `results/final.json`: test-split comparison with confidence intervals and paired differences
- `results/baselines.json`: no-LLM baselines
- `results/evolution.png`: J over generations for both lineages
- `results/test_comparison.png`: test comparison chart

## Layout

- `harness/`: agent, enforcer, policy/genomes, eval, evolve (critic + gate), immune, search, baselines, final, plots
- `harness/data/`: CSL/GLEIF loaders, case construction, injections
- `harness/scripts/`: dataset build, verification, smoke test, database snapshot export and load
- `data/`: cases, database snapshot and raw source files (see `data/README.md`)
- `scripts/run_experiments.sh`: pipeline runner; `tests/`: unit tests; `results/`: outputs; `docs/`: proposal and report

## Notes

- `qwen2.5:7b` is used because Ollama's parser drops `qwen3:8b` tool calls.
- Thinking is disabled (`LLM_THINK=false`) for throughput.
- Fallbacks: `LLM_PROVIDER=openrouter` and `EMBED_PROVIDER=voyage` (set the matching API keys in `.env`).

## AI Usage Declaration

No generative AI tools were used in the preparation or execution of this project.
