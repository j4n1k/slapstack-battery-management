# Runtime Map — `slapstack-battery-management`

This document records the **observed** state of the repository at audit time
(commit `c2c4d7e`, plus a large set of uncommitted staged changes — see
`docs/stabilization-findings.md`). It is a map of how the project is wired today,
not how it ought to be. "Observed" means verified by reading code and by running
it locally; "intended" means stated by README/docs but not verified.

---

## 1. Python package roots and import relationships

There are **three local Python packages** plus an experiments tree that is
imported as a package:

| Package / module path on disk | Import name | Notes |
|---|---|---|
| `1_environment/slapstack/slapstack/` | `slapstack` | The simulator. |
| `2_control/slapstack-controls/slapstack_controls/` | `slapstack_controls` | Heuristics (storage, retrieval, charging, output converters). Depends on `slapstack`. |
| `experiments/` | `experiments`, `experiments.rl`, `experiments.slap_comparison` | Hydra trainer + comparison scripts. Not a pip package; imported via `PYTHONPATH=.`. |
| `tests/` | `tests` (only if repo root is on `PYTHONPATH`) | Test module; also contains duplicate `experiment_commons.py` and ad-hoc RL scripts. |

Each package has its **own nested `setup.py`**:

- `1_environment/slapstack/setup.py` → builds/installs `slapstack` 0.1.1,
  `python_requires='>3.6.8'`, `install_requires=['gym','numpy','joblib','pandas','scipy']`.
  Note: lists the legacy **`gym`** package, but the code imports `gymnasium`
  (aliased as `gym`) — see §6.
- `2_control/slapstack-controls/setup.py` → installs `slapstack-controls` 0.1.1,
  `install_requires=['slapstack','numpy']`. So the controls package resolves
  `slapstack` from the environment (installed or on `PYTHONPATH`).

There is also a **repo-root `pyproject.toml`** (newly added, staged but not
committed) declaring `name = "slapstack"`, `requires-python = ">=3.11"`, and a
`[tool.setuptools.packages.find]` that searches `1_environment` and `2_control`
for `slapstack*` / `slapstack_controls*`. This is a single-project build that
installs **both** packages at once, but its project name collides with the
nested `slapstack/setup.py` (`name = "slapstack"`).

Import direction (observed):

```
experiments.rl.trainer
  └─ experiments.slap_comparison.experiment_commons   (ExperimentLogger, LoopControl, ...)
  └─ experiments.rl.custom_callbacks
  └─ slapstack                                          (SlapEnv)
  └─ slapstack.interface_templates                     (SimulationParameters)
  └─ slapstack_controls.output_converters               (FeatureConverterCharging)
  └─ slapstack_controls.storage_policies                (ClosestOpenLocation, BatchFIFO, ...)
  └─ slapstack_controls.charging_policies               (LowTHChargePolicy, FixedChargePolicy, ...)

slapstack_controls.*  └─ slapstack.*  (core, core_events, interface_templates, helpers, ...)

experiments.slap_comparison.experiment_commons
  └─ slapstack, slapstack.core_state, slapstack.helpers, slapstack.interface_templates
  └─ slapstack_controls.charging_policies, slapstack_controls.storage_policies
  └─ stable_baselines3   (imported at module top-level even for non-RL use!)
```

Key observation: `experiments/slap_comparison/experiment_commons.py:10` does
`from stable_baselines3 import DQN, TD3, PPO, SAC` **at module import time**, so
*every* user of `ExperimentLogger`/`LoopControl`/`run_episode` pulls in
stable-baselines3 + torch, even for a pure simulation run. This contradicts the
goal of keeping simulation execution independent of SB3/WandB.

---

## 2. Required installation order (as documented vs as observed)

README "Getting Started" says:

```
pip install 1_environment/slapstack
pip install 2_control/slapstack-controls
python slap_strategy_cmp_crossstacks.py   # from experiments dir
python slap_strategy_cmp_wepastacks.py
```

Observed:

1. The two `setup.py` packages can be installed in that order, but the nested
   `slapstack/setup.py` lists `gym` (unavailable / unused) and pins nothing.
2. The repo-root `pyproject.toml` is the more complete dependency set and is
   what the actual `.venv` was built against (it has `uv.lock` — the env was
   created with `uv`, not `pip`; the venv has **no `pip` module**).
3. `requirements.txt` (root) pins **both** `gym==0.26.2` and
   `gymnasium==0.26.3` and old pins (`numpy==1.25.2`, `pandas==2.0.3`,
   `scipy==1.11.4`). The live `.venv` instead has `numpy 2.4.5`,
   `pandas 3.0.3`, `scipy 1.17.1`, `gymnasium 1.2.3`, and **no `gym`**.
   So `requirements.txt` does not describe the working environment.
4. There is no single canonical install command. Three sources disagree:
   nested `setup.py` (two `pip install`s), root `pyproject.toml` (one project),
   and `requirements.txt` (stale pins).

---

## 3. Available simulation, training, and evaluation entry points

| Entry point | How it is run today | External deps it imports | Status (observed) |
|---|---|---|---|
| `experiments/rl/trainer.py` | `python experiments/rl/trainer.py [hydra overrides]` from repo root with `PYTHONPATH=1_environment/slapstack;2_control/slapstack-controls;.` | hydra, omegaconf, pandas, numpy, sb3_contrib (MaskablePPO, ActionMasker), stable_baselines3 (DQN,SAC,PPO,RecurrentPPO), torch, tensorboard, wandb, `experiments.*`, slapstack, slapstack_controls | Runs training, but **requires WandB network** and **crashes after a short run** loading a non-existent best model (see findings). Eval setting fails with sb3-contrib 2.8 API incompat. |
| `experiments/rl/run_trainer.sh` | bash | hardcoded `/home/janikbischoff/...` path, `sudo`, venv path | **Machine-specific; will not run elsewhere.** |
| `experiments/slap_comparison/slap_strategy_cmp_wepastacks.py` | `python slap_strategy_cmp_wepastacks.py` (from that dir) | `from experiment_commons import run_episode` (flat import — only works if CWD/`PYTHONPATH` is that dir) | Inconsistent import style (flat) vs crossstacks script (package). |
| `experiments/slap_comparison/slap_strategy_cmp_crossstacks.py` | from repo root | `from experiments.slap_comparison.experiment_commons import run_episode` (package import) | Import style differs from the wepastacks sibling. |
| `experiments/charging_comparison/charging_threshold_cmp_wepastacks_bm.py` (and `crossstacks_bm`, `partitions_wepa`) | from `charging_comparison` dir | `from experiment_commons import ...` — but `experiment_commons.py` lives in `slap_comparison/`, not here | **Broken**: `ModuleNotFoundError: experiment_commons` (verified). |
| `experiments/slap_comparison/experiment_commons.py` (`run_episode`) | imported by the cmp scripts | stable_baselines3 at top level, slapstack, slapstack_controls, tqdm | Usable as a library; pulls SB3 unconditionally. |
| `tests/test_bm.py` | `python -m pytest tests/test_bm.py` (or run as TestCase) | gymnasium, sb3_contrib, stable_baselines3, torch, slapstack, slapstack_controls, `tests.experiment_commons`, `tests.model` | Large TestCase; several `assert == 463.81...` brittle KPI assertions; references `OpportunityChargePolicy` which is **not defined** in `charging_policies.py` (only `Opportunistic` exists). |
| `tests/maskable_ppo_parallel.py`, `tests/dqn.py`, `tests/mcts.py`, `tests/lookahead.py`, `tests/ppo_trxl.py` | `python tests/<name>.py` | sb3, torch, etc. | Ad-hoc RL experiment scripts (see `tests/run_trainer.sh`). |
| No standalone simulation runner | — | — | **There is no single canonical command that runs one deterministic simulation without RL/WandB.** |

---

## 4. External dependencies imported by each entry point

From `pyproject.toml` `[project].dependencies` (the canonical modern list):

`pandas, numpy, scikit-learn, gymnasium, torch, wandb, scipy, joblib, setuptools,
sortedcollections, sortedcontainers, nbstripout, nbformat, tqdm, matplotlib,
seaborn, line-profiler>=5.0.2, sb3-contrib>=2.0.0, hydra-core>=1.3.2,
tensorboard>=2.20.0, einops>=0.8.2, tyro>=1.0.13`.

Per entry point (observed by import scan):

- **Simulator (`slapstack`)** core needs: `numpy`, `scipy`, `pandas`,
  `gymnasium` (as `gym`), `sortedcontainers`, `sortedcollections`, `joblib`,
  `line_profiler`. It does **not** need torch/sb3/wandb/hydra.
- **Controls (`slapstack_controls`)** needs: `slapstack`, `numpy`,
  `stable_baselines3` (imported in `charging_policies.py:11`:
  `from stable_baselines3 import DQN, SAC` — used only for type checks in
  commented/legacy code paths), `sortedcontainers`.
- **Trainer** additionally needs: `hydra`, `omegaconf`, `sb3_contrib`,
  `stable_baselines3`, `torch`, `tensorboard`, `wandb`, `pandas`.
- **`experiment_commons.py`** needs `stable_baselines3` and `tqdm` at import time.

Missing in the live venv: only **`gym`** (which is unused by the code).
Everything else (numpy/scipy/pandas/torch/sb3/sb3_contrib/hydra/wandb/tensorboard/
einops/tyro/sklearn/tqdm/...) is installed.

---

## 5. Machine-specific paths and environment assumptions

- `experiments/rl/run_trainer.sh` and `tests/run_trainer.sh` hardcode
  `PROJECT_DIR="/home/janikbischoff/Documents/projects/slapstack-battery-management"`
  and a venv path under `/home/janikbischoff/.virtualenvs/...` or
  `.../slapstack-battery-management/bin/activate`, and run via `sudo`.
  These will not work on any other machine or on Windows.
- `get_layout_path` / `get_partitions_path`
  (`experiments/slap_comparison/experiment_commons.py:490,546`) walk up from
  `Path().resolve()` to find a `pyproject.toml`, then build
  `1_environment/slapstack/slapstack/use_cases/<uc>/...`. This is CWD-dependent
  and assumes the repo root contains `pyproject.toml`.
- The trainer (`experiments/rl/trainer.py:250`) uses
  `BASE_DIR = os.path.dirname(os.path.abspath(__file__))` and writes logs/checkpoints
  under `./logs`, `./dqn_charging_tensorboard/`, `wandb/`, etc. relative to CWD.
- Logs / distance-matrix / predecessor `.npy` caches are written next to the
  scripts (`experiments/slap_comparison/*.npy`, `tests/*.npy`) and under
  `1_environment/.../use_cases/*/partitions/` (untracked, generated at runtime).
- The `.venv` present in the workspace is a **uv** venv (Python 3.13.11) with no
  `pip`; the system default `python` is 3.14.6. Neither matches the
  `requirements.txt` pins.

---

## 6. gym vs gymnasium inconsistency

- `requirements.txt` lists `gym==0.26.2` **and** `gymnasium==0.26.3`.
- `1_environment/slapstack/setup.py` lists `gym` only.
- The code imports `gymnasium` exclusively and aliases it: `import gymnasium as gym`
  (`interface.py:4`, `core.py:5`). A repo-wide grep for `import gym` / `from gym`
  (the real `gym` package) returns **no matches**. So `gym` is a dead dependency.
- The live venv has `gymnasium 1.2.3` and no `gym`; the simulator imports fine.
- `gymnasium 1.x` is much newer than the pinned `0.26.3`; some API surface
  (e.g. `np.bool8` in `interface.py:649`, see findings) is incompatible with the
  installed `numpy 2.4`.

---

## 7. Hydra configuration composition

Trainer entry: `experiments/rl/trainer.py:248`
`@hydra.main(config_path="./config", config_name="config")`.

`experiments/rl/config/config.yaml`:

```yaml
defaults:
  - model: base_ppo
  - task: combined
  - sim_params: 4cs-7agv-1pt-cross
  - _self_
```

So a config is composed from three groups:

- `config/model/*.yaml` → `model.agent.name` ∈
  {`base_ppo`, `ppo`, `dqn`, `sac`, `recppo`, `mbrl`} (some files are staged
  additions; `dqn.yaml`, `sac.yaml`, `ppo.yaml`, `recppo.yaml` are staged
  deletions in git status — see findings).
- `config/task/*.yaml` → `task.name` ∈
  {`go_charging`, `combined`, `charging_continous`, `charging_discrete`,
  `go_charging_continous`} with `task.reward_setting` and
  `task.charging_thresholds`.
- `config/sim_params/*.yaml` → use case, `n_agvs`, `n_cs`, partition counts.
  `4cs-7agv-1pt-cross` is the active default; `3cs-40agv-14pt-wepa`,
  `base_sim_params`, `2cs-1agv-minislap` also exist (some staged add/delete).

Top-level `experiment.*` holds run controls: `setting` (`train`/`eval`),
`model_path`, `log_dir`, `total_timesteps`, `eval_freq`, `n_eval_episodes`,
`t_pt` (training partitions), `e_pt` (eval partitions), `feature_list`, and
`id` (timestamp + sim_params-derived string). `evaluation.eval_partitions`
lists the partitions for `run_evaluation`.

Composition is plain Hydra defaults list; no custom `ConfigStore` registration
or schema validation was observed.

---

## 8. Train and evaluation partition selection

- Training partitions: `experiment.t_pt` (default `[0]`).
- Eval partitions: `experiment.e_pt` for the post-training `run_evaluation`
  (default `[1]`), **and** `evaluation.eval_partitions` (default
  `[0..13]`) is also defined but used only inside `run_evaluation` — which
  actually iterates `cfg.evaluation.eval_partitions`, not `cfg.experiment.e_pt`.
  So `e_pt` is effectively unused for evaluation; `eval_partitions` is the real
  source of truth. This is an inconsistency (see findings).
- `sim_params.use_case_n_partitions` and `use_case_partition_to_use` select the
  order partition. For `wepastacks_bm` the README/tests use 20 partitions
  partitioned by week (`partition_by_week=True`); the active default sim_params
  (`4cs-7agv-1pt-cross`) uses `crossstacks_bm` with `use_case_n_partitions=2`.
- `evaluation.eval_partitions` lists 14 partitions (`[0..13]`), but the active
  default sim_params declares only 2 partitions for `crossstacks_bm`. The list
  length does not match the use case's partition count. (Verified mismatch;
  intended source of truth unclear — reported, not silently resolved.)

---

## 9. Model / task / action-space combinations

Strategy configuration is computed in `SlapEnv.__setup_strategy_config`
(`interface.py:329`) from the counts of storage/retrieval/charging/go_charging
strategies passed via `action_converters`. The trainer's `get_env`
(`experiments/rl/trainer.py:31`) always passes:

```python
[BatchFIFO(), ClosestOpenLocation(very_greedy=False), FixedChargePolicy(100)]
```

i.e. 1 retrieval (`BatchFIFO`), 1 storage (`ClosestOpenLocation`), 1 charging
(`FixedChargePolicy`), 0 go_charging → **strategy_configuration = 4**
(Fixed storage + fixed retrieval + go_charging handled by RL). Verified:
`strategy_configuration: 4`, `action_space: Discrete(5)` where 5 =
`len(charging_thresholds)`.

Action space per config (`interface.py:382`):

- config 4 with list `charging_thresholds` → `Discrete(len(thresholds))`.
- config 4 with tuple `(low, high)` → `Box(low, high)`.
- config 9 (all fixed incl. charging) with list thresholds → `Discrete(n_thresholds)`.

Decision modes surfaced to the agent depend on `autoplay()` (`interface.py:315`):
for config 4, `delivery`, `retrieval`, and `charging_check` are all autoplayed;
only `charging` is exposed to the RL agent when an `output_converter` is present.
With `task=combined` (`charging_thresholds=[0,100]`, config 9-style combined)
the go-charge + duration decision is combined. See `docs/simulation-flow.md`.

`valid_action_mask` (`interface.py:617`) has three branches: a `MultiDiscrete`
branch (uses removed `np.bool8` — latent crash on numpy 2.x), a 2-action branch
(`action_space.n == 2 and thresholds[1] == 100`), and the general Discrete
branch.

---

## 10. How the local controls package resolves its SLAPStack dependency

- `2_control/slapstack-controls/setup.py` declares `install_requires=['slapstack','numpy']`.
  So when installed via its own `setup.py`, it expects `slapstack` to already be
  pip-installed (from `1_environment/slapstack/setup.py`).
- When running from source (the common case in this repo), both are resolved via
  `PYTHONPATH=1_environment/slapstack;2_control/slapstack-controls`.
- The repo-root `pyproject.toml` instead installs both packages together via
  `[tool.setuptools.packages.find]` searching both directories; but its project
  `name = "slapstack"` collides with the nested package, so installing the root
  project and the nested `slapstack/setup.py` in the same environment is
  ambiguous.

---

## 11. Current commands attempted and their results (audit)

Run on the existing uv venv (Python 3.13.11), `PYTHONPATH` set to the two
package roots + repo root.

1. `python -c "from slapstack import SlapEnv"` → OK.
2. `python -c "from slapstack_controls.charging_policies import FixedChargePolicy"` → OK.
3. Import matrix: all `pyproject.toml` deps present **except `gym`** (unused).
4. `python experiments/rl/trainer.py experiment.setting=train experiment.total_timesteps=1000`
   → training runs, **WandB connects to the network** (run URL printed), then
   crashes: `FileNotFoundError: ...\logs\<id>\BasePPO\..\best_model.zip`
   at `trainer.py:497` (unconditional load of a best model that no eval saved
   because `eval_freq=200000 > total_timesteps=1000`).
5. `... experiment.setting=eval experiment.model_path=./best_model/best_model_R1.zip`
   → `TypeError: MaskableActorCriticPolicy.__init__() got an unexpected keyword
   argument 'use_sde'` at `trainer.py:501` (sb3-contrib 2.8 API incompat), and
   the configured path points at a deleted/missing model file.
6. Pure simulation via `SlapEnv` + `ExperimentLogger(enable=False)` on `minislap`
   → runs to completion of 25 decisions; strategy_configuration 4,
   `Discrete(5)`; batteries stay within ~[18.5, 100.0]. So the **core simulator
   is executable** once a logger and PYTHONPATH are supplied.
7. `python -c "import experiment_commons"` with
   `PYTHONPATH=experiments/charging_comparison` → `ModuleNotFoundError` (the
   charging comparison scripts are broken by the folder reorg).
