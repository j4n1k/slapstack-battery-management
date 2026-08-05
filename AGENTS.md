# AGENTS.md

## Project purpose

This repository extends SLAPStack for battery-management research.

Priorities, in order:

1. correct simulation behavior;
2. scientifically defensible experiments;
3. minimal and understandable implementations;
4. reproducible results;
5. performance improvements that preserve intended behavior.

Do not optimize for architectural elegance at the expense of these goals.

## Core working principles

* Inspect the relevant execution path before changing it.
* Diagnose concrete causes before refactoring.
* Prefer the smallest coherent change that solves the demonstrated problem.
* Preserve behavior outside the explicit scope of the task.
* Do not introduce frameworks, registries, plugin systems, compatibility layers, or abstractions without a clear current need.
* Reuse existing repository conventions before introducing new ones.
* Do not add fallback or defensive behavior that silently hides simulation, configuration, or RL errors.
* Distinguish confirmed findings, interpretations, and open hypotheses.
* Use controlled comparisons and fixed seeds when investigating behavior.
* Remove superseded code, scripts, and documentation rather than accumulating alternatives.
* Stop when the task and its acceptance criteria are satisfied.

### Precision and context efficiency

Use repository context deliberately.

* Search for relevant symbols, paths, and configuration before opening broad parts of the repository.
* Read the smallest relevant set of files and sections needed to understand the execution path.
* Use existing documentation and prior findings instead of re-deriving known context.
* Do not repeatedly inspect unchanged files or rerun unchanged checks without a reason.
* Do not copy large source files into plans or reports when a path and focused explanation are sufficient.
* Keep plans proportional to the task.
* Do not narrate routine tool use.
* Prefer evidence from code, tests, and executions over speculative explanation.
* Keep final reports concise and state only material findings, changes, validation results, and uncertainty.

## Task execution

For non-trivial work, use the relevant task specification under:

```
docs/tasks/active/
```

A task specification should define:

* the goal;
* scope and non-goals;
* accepted behavior changes;
* required evidence;
* execution budget;
* completion criteria.

Task-specific requirements override general workflow preferences, but they do not override simulation integrity, reproducibility, or honest scientific reporting.

When no task specification exists, derive a minimal working contract from the user request. Do not create a task document for a small, self-contained change unless it adds lasting value.

Before editing:

1. identify the relevant execution path;
2. establish the current behavior;
3. identify the intended change;
4. determine the smallest useful validation;
5. check whether the change affects scientific semantics.

For an intended behavior change, state:

* what changes;
* why the change is intended;
* which invariants remain unchanged;
* how the new behavior will be validated.

Do not broaden the task because adjacent cleanup or redesign appears attractive.

## Repository map

The main areas are:

* `1_environment/`: SLAPStack simulation and state transitions;
* `2_control/`: heuristic controls, converters, rewards, and RL-facing logic;
* `experiments/`: experiment configuration and execution;
* `docs/research/`: research papers and extracted paper notes;
* `docs/rl/`: durable RL analyses and modeling decisions;
* `docs/tasks/active/`: current non-trivial task specifications.

Do not move responsibilities between these areas without a concrete reason.

### Documentation structure

Documentation is organized in tiers by longevity:

**Permanent reference** (rarely changes; onboards new users and agents):
* `README.md` — project overview, use cases, battery management, decision
  modes, installation, and experiment commands.
* `docs/architecture.md` — package structure, imports, entry points, Hydra
  configuration, simulator lifecycle, performance, and known limitations.
* `docs/simulation-flow.md` — the event/decision state machine with
  concrete class/function references.

**Durable modeling decisions** (updated when models or rewards change):
* `docs/rl/battery_model.md` — battery capacity, consumption/charging
  rates, action semantics, emergency charging.
* `docs/rl/flow_time_reward.md` — flow-time reward mathematical derivation.
* `docs/rl/crossstacks_battery_management.md` — CrossStacks-only RL
  documentation, baselines, training setup, results.
* `docs/rl/wepastacks_battery_management.md` — WEPAStacks-only RL
  documentation, baselines, training setup, results.

**Known issues** (updated as issues are fixed or discovered):
* `docs/known-issues.md` — unfixed defects, suspected defects,
  configuration inconsistencies, and maintainability problems.

**Research** (papers and extracted notes):
* `docs/research/` — source PDFs and Markdown notes for SLAPStack,
  CROSSStacks, and WEPA battery management papers.

**Active tasks** (current task contracts; deleted when complete):
* `docs/tasks/active/` — non-trivial task specifications.

**Transient notes** — do not commit.  If committed, extract durable
findings into the appropriate tier and delete the transient file.  Git
history is the archive for superseded content.

### Use-case boundary

`crossstacks_bm` and `wepastacks_bm` are **different warehouses** with
different layouts, fleet sizes, battery capacities, storage policies,
charging thresholds, and order streams.  Never mix their results, configs, or
conclusions in the same document section.  Keep their documentation separate:
`docs/rl/crossstacks_battery_management.md` and
`docs/rl/wepastacks_battery_management.md`.  When reporting diagnostic
results, training setups, or baselines, state clearly which use case they
belong to.

## Tool use and canonical commands

Prefer repository-native tools, scripts, and entry points.

The repository manages environments with [`uv`](https://docs.astral.sh/uv/) and
runs tests with `pytest`. There is no CI workflow, no `Makefile`/`justfile`, and
no test-runner wrapper; every canonical command below is invoked through
`uv run` so it resolves the project virtual environment automatically. Commands
were established from `pyproject.toml`, `README.md`, `experiments/rl/README.md`,
the documented install steps, and direct execution of the cheap ones.

No Python lint, format, or static-type checker is configured in this repository
— no `ruff`, `black`, `isort`, `mypy`, `pylint`, or `flake8` config exists in
`pyproject.toml` and none of these tools are installed. `nbstripout` ships under
the `[dev]` extra for stripping Jupyter notebook outputs, but it is not a code
formatter and no notebooks live in the simulation/RL path. Those rows therefore
record that no suitable command currently exists; add tooling there before
filling them in.

`experiments/run_simulation.py` uses a null logger (no file IO).
`experiments/regenerate_layouts.py`, `experiments/reference_cases.py`, and
`experiments/rl/trainer.py` write files (layouts, caches, CSV logs, checkpoints,
wandb/tensorboard runs) and are state-changing.

| Purpose                                | Canonical command | Default handling               |
| -------------------------------------- | ----------------- | ------------------------------ |
| Install or synchronize the environment | `uv pip install -e ".[rl,dev]"` (add `,viz` for plots) | Ask if dependencies change     |
| Focused unit tests                     | `uv run pytest tests/test_smoke.py -v` (also `tests/test_characterization.py`, `tests/test_layout_regression.py`, `tests/test_run_simulation.py`) | Allow                          |
| Focused RL tests                       | `uv run pytest tests/test_rl_chain.py tests/test_reward_shaping.py -v` | Allow                          |
| Full test suite                        | `uv run pytest` | Ask when potentially expensive |
| Lint check                             | none configured (no lint tool installed or configured) | Allow (n/a until added)         |
| Format check                           | none configured (`nbstripout` only strips notebook outputs; no code formatter configured) | Allow (n/a until added)         |
| Type check                             | none configured (no `mypy`/`pyright` config) | Allow (n/a until added)         |
| Minimal simulation smoke test          | `uv run python experiments/run_simulation.py --use-case minislap --seed 56513 --max-decisions 25` | Allow                          |
| Fixed-policy battery diagnostic        | `uv run python experiments/run_simulation.py --use-case crossstacks_bm --n-agvs 7 --n-cs 4 --battery-capacity 100 --charging-strategy low_th --seed 56513` (~1 min, no IO; for a faster check drop `--use-case` to `minislap`) | Ask                            |
| Layout validation                      | `uv run pytest tests/test_layout_regression.py -v` | Allow                          |
| Order-stream characterization          | `uv run python experiments/characterize_order_stream.py --use-case wepastacks_bm` (also `crossstacks_bm`; deterministic, read-only; writes JSON summary to `experiments/outputs/order_stream_stats/`) | Allow                          |
| Layout-dependent cache regeneration    | `uv run python experiments/regenerate_layouts.py` (overwrites `*_bm` layout CSVs and deletes `predecessors_*.npy` / `distance_matrix_*.npy` caches) | Ask                            |
| Short RL training smoke test           | `uv run python experiments/rl/trainer.py model=ppo_cross sim_params=4cs-7agv-2pt-cross task=go_charging experiment.total_timesteps=16384 experiment.use_wandb=false` (one rollout + mandatory end-of-train eval; faster random-policy signal check: `uv run python experiments/rl/test_crossstacks_rl.py`, ~45 s) | Ask                            |
| Long RL training                       | `uv run python experiments/rl/trainer.py model=ppo_wepa sim_params=3cs-40agv-14pt-wepa task=go_charging experiment.total_timesteps=4000000 experiment.use_wandb=false` | Explicit approval required     |
| Full experiment matrix                 | `uv run python experiments/slap_comparison/slap_strategy_cmp_crossstacks.py` (note: `experiments/charging_comparison/charging_threshold_cmp_*.py` have broken flat imports — see `docs/known-issues.md` C4) | Explicit approval required     |

Classify commands by effect:

* **Read-only and cheap:** inspection, search, status, focused tests, and small deterministic checks.
* **State-changing:** formatting, dependency changes, cache regeneration, generated artifacts, and experiment output.
* **Expensive:** long simulation runs, RL training, benchmark portfolios, and full experiment matrices.
* **Destructive or external:** deletion, history rewriting, pushing, publishing, and remote actions.

Do not run expensive, destructive, or external commands merely because they are available.

Do not launch long RL training or a full experiment matrix unless it is explicitly required by the task or separately approved.

If no suitable canonical command exists, first determine whether a small repository-native wrapper is justified. Do not introduce a new task runner or toolchain solely for agent convenience.

## Simulation integrity

Simulation changes require a clear distinction between:

* a confirmed defect;
* an intended modeling extension;
* instrumentation;
* a performance change intended to preserve behavior.

### Confirmed defects

For a confirmed defect:

1. reproduce the issue;
2. identify the exact execution path;
3. add a focused regression test that fails before the correction when practical;
4. make the smallest correction;
5. compare relevant outputs before and after.

### Intended modeling extensions

For a new modeled behavior:

1. document the intended semantics;
2. identify affected and unaffected behavior;
3. implement the smallest coherent extension;
4. add tests for the accepted semantics;
5. compare the new behavior with an appropriate reference.

Do not prematurely encode uncertain scientific interpretations as permanent regression tests.

### Preserved semantics

Unless explicitly in scope, preserve:

* event ordering;
* simulation timestamps;
* order semantics;
* AMR state transitions;
* charging semantics;
* storage and retrieval decisions;
* KPI definitions;
* termination conditions;
* fixed-seed reproducibility where promised.

Do not fix poor RL behavior by modifying simulator state after an action.

Never:

* correct battery levels selected or caused by an RL action;
* force an AMR to charge or remain working;
* replace an RL action with a heuristic action;
* silently repair an invalid state and continue;
* alter charging targets after selection;
* change evaluation semantics to make a policy appear better.

Invalid physical or semantic actions may be rejected through the existing action masks.

## Layout and cache handling

Layout loading must not depend on incidental file-encoding artifacts such as a UTF-8 byte-order mark.

When generating or changing a layout:

* preserve the intended orientation;
* verify the resulting dimensions;
* verify source, sink, storage, and charging-station locations;
* identify all layout-dependent route and predecessor caches;
* invalidate or regenerate affected caches;
* add a focused regression test for the accepted layout.

Do not trust an existing route or predecessor cache after the corresponding layout changes.

Do not regenerate unrelated caches.

## Battery-management RL

The existing RL training setup is operational. Do not replace it with another RL framework unless explicitly requested.

For RL work, reason about:

* decision timing;
* observation content;
* action semantics;
* reward definition;
* temporal credit assignment;
* interaction with fixed policies;
* scenario and partition selection;
* termination behavior;
* operational evaluation.

A functioning PPO update does not establish that:

* the environment is modeled correctly;
* the reward represents the intended objective;
* the policy learned useful behavior;
* operational performance improved.

Always distinguish:

* optimizer activity;
* cumulative reward;
* learned action behavior;
* episode completion;
* operational performance.

Use the RL-diagnosis skill for substantial investigations of unexpected learning or policy behavior.

### Agent control

Keep the RL agent responsible for its selected valid actions.

Action masks should encode physical or semantic validity, not a desired charging policy.

Do not use masks to force:

* charging below a preferred battery threshold;
* working during high workload;
* a preferred charging target;
* a maximum number of charging AMRs;

unless the condition is an actual modeled system constraint.

Do not add corrective simulator behavior that outgames the RL action loop.

### Rewards

Rewards should be derived as directly as practical from the stated operational objective.

Do not add weighted proxy terms merely to push the policy away from undesirable behavior.

Additional objectives, penalties, or constraints require an explicit scientific justification.

Do not repeatedly reward a cumulative KPI when an incremental formulation is required.
Current reward formulations, their status, assumptions, and validation
evidence belong in `docs/rl/flow_time_reward.md`.

Consult that document before changing reward semantics. Do not treat a proposed formulation as settled unless it is documented as accepted.

### Observations and actions

Do not add observation features without identifying information that is missing from the current decision.

Check whether the policy has the information required to assess:

* the controlled AMR;
* current workload;
* fleet availability;
* charging occupancy;
* relevant episode or workload context.

Keep the action space limited to operationally distinct alternatives.

Do not combine charging decisions with unrelated controls without evidence that the current decomposition removes relevant decision value.

Current observation and action-space decisions belong in durable documents under `docs/rl/`.

### Evaluation

Evaluate learned and reference policies on identical scenarios and seeds.

For relevant battery-management evaluations, report at least:

* terminal status;
* completed and unfinished orders;
* average service time in seconds;
* charging-action share;
* relevant battery and charging behavior.

Do not compare average service times from incomplete and complete runs as equivalent outcomes.

Use held-out scenarios or partitions when assessing generalization.

Do not infer scientific improvement from a single stochastic run.

Prefer deterministic simulations, fixed-policy comparisons, and short diagnostic runs before long training.

## Research sources

Research sources are stored under:

```
docs/research/
```

Before using web search or relying on memory:

1. inspect the relevant local research index and paper notes;
2. prefer an existing, adequate Markdown version;
3. inspect the source PDF when exact wording, equations, figures, tables, or ambiguous passages matter;
4. use external search when local sources are missing, insufficient, or require current verification.

Use the paper-inspection skill when a paper must be extracted, reviewed, or converted.

Do not convert all PDFs automatically during unrelated tasks.

Paper-derived claims must reflect what the paper states. Clearly distinguish:

* direct paper content;
* inference;
* criticism;
* project-specific interpretation.

Do not cite or attribute a claim to a paper that has not been inspected.

## Documentation

Do not create a new Markdown report for every investigation.

Use the documentation structure described under "Documentation structure"
above.  In summary:

* `README.md` — project overview and onboarding;
* `docs/architecture.md` — codebase wiring and internals;
* `docs/simulation-flow.md` — event state machine;
* `docs/rl/` — durable RL analyses and modeling decisions;
* `docs/known-issues.md` — unfixed defects;
* `docs/research/` — papers and paper notes;
* `docs/tasks/active/` — current task contracts;
* `experiments/rl/README.md` — RL commands and brief usage.

Update an existing canonical document when one already covers the topic.

Temporary investigation notes should not remain in permanent documentation.

Delete or merge superseded reports once their valid findings have been
retained.  Git history is the archive.

Do not duplicate the same rule or conclusion across multiple documents
unless each location has a distinct purpose.

## Tests and experiments

Use focused tests for confirmed behavior and regressions.

Prefer the smallest diagnostic run that can answer the current question.

For controlled comparisons, keep fixed unless explicitly under investigation:

* layout;
* order stream;
* seed;
* policies not under investigation;
* fleet configuration;
* battery configuration;
* partition;
* termination conditions.

Change one relevant factor at a time.

Do not launch long RL training to answer a question that can be answered with:

* code inspection;
* a unit test;
* a deterministic simulation;
* a fixed action trace;
* a fixed-policy comparison;
* a short controlled run.

Record enough configuration and seed information to reproduce material findings.

Do not interpret failed or incomplete runs as directly comparable to completed runs.

## Completion requirements

Before finishing a task:

* run the relevant focused tests;
* run the smallest meaningful simulation or diagnostic when applicable;
* check for unintended behavior changes;
* remove temporary scripts, files, logs, and debug output;
* consolidate durable documentation;
* report remaining uncertainty;
* state exactly which files changed and why;
* state which commands were run and their outcomes.

Use a concise completion report with:

1. result;
2. changed files;
3. validation;
4. remaining uncertainty.

Do not claim that a task is verified when required checks were not run or did not complete.
