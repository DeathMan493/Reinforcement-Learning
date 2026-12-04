# Planner-assisted recovery experiment

This is a **separate method**, added after the original sparse-reward warehouse experiments failed. Historical `warehouse_marl` implementations and frozen results are unchanged.

## Responsibility split

- A shared neural PPO task selector chooses an unreserved requested shelf for an idle robot.
- An explicit orientation-aware A* planner controls primitive turns, forward movement, pickup, delivery and return/unload.
- The dispatcher reserves tasks and uses global robot/shelf/map information at execution.
- The simulator still produces and verifies real shelf deliveries. Training losses and assignment penalties are never reported as deliveries.

This is not decentralized primitive-action MAPPO, learned navigation, learned collision avoidance, or an isolated algorithm replacement under the original observation contract.

## Controls and learning conditions

1. Uniform random shelf assignment with the same planner.
2. Nearest-shelf assignment with the same planner.
3. Minimum estimated roundtrip-cost assignment with the same planner.
4. Untrained neural task selector (three initializations).
5. Sparse-delivery PPO (three training seeds; 500,000 steps each).
6. PPO with a normalized assignment-distance penalty of 0.25 (same budget and seeds).
7. Nearest-shelf imitation-only neural checkpoint (three training seeds; 20,000 data-collection steps each, then 100 supervised epochs).
8. Imitation warm start plus PPO and imitation regularization (20,000 imitation-data steps plus 500,000 PPO steps per seed; imitation coefficient 1).

The guided branch was registered after exploratory validation showed inconsistent unguided PPO, and before final recovery test episodes were evaluated. The imitation-only checkpoint is essential: it prevents attributing teacher-driven performance to PPO.

## Scope and evaluation

Train on the 14 × 16 small warehouse with two robots, four requests and a 1,000-step horizon. Fixed final policies are tested on fresh reserved seeds. Secondary tests change warehouse size and robot count without retraining. The global task selector does not consume the local sensor-radius observations, so radius-one and radius-two variants must not be counted as separate independent experiments for this method.

All policies and controls use the same navigation code, task-reservation rules, simulator dynamics and evaluation seeds. Learned-method means and sample SD use independent trained policies; heuristic baselines have no training-seed SD. More delivery performance after adding a planner demonstrates the combined system's performance; it does not establish that PPO alone solved the original task or beats a heuristic.

## Artifacts and commands

- `runs/recovery_20261123/PLAN.json`: original recovery registration.
- `GUIDED_PLAN.json`: separately registered guided extension and its reason.
- `training/`: all runs, initial/final checkpoints and validation curves.
- `evaluation/`: individual held-out episode records.
- `PRIMARY_RESULTS.json`: completed primary task results, once available.
- `RECOVERY_RESULTS.json`: primary and secondary results, progressively written.
- `status.json`, `guided_status.json`, `finalization_status.json`: execution status.
- `source/`: exact source copies used for experiment traceability.

Run the registered batches with `python -m recovery.run_recovery`, `python -m recovery.run_guided`, and `python -m recovery.finalize`. Output directories refuse overwriting. Do not rerun these commands over an existing batch.

### Use the trained policy

Run from `coding` using the project Python interpreter. A fresh evaluation folder is required:

```powershell
.\.venv\Scripts\python.exe -m recovery.evaluate --checkpoint runs/recovery_20261123/training/ppo_sparse/seed_210/final.pt --layout warehouse_small --agents 2 --episodes 30 --seed-start 2100000000 --output runs/my_recovery_evaluation
```

For a matched control, replace `--checkpoint ...` with `--heuristic random`, `--heuristic nearest` or `--heuristic cost`, preserving the map, team size and episode seeds and choosing another output folder. New user evaluations are separate from the registered result matrix.

To train another policy without overwriting registered runs:

```powershell
.\.venv\Scripts\python.exe -m recovery.learn --seed 230 --episodes 500 --output runs/my_new_ppo_selector
```

The saved demonstration is `documentation/recovery_results/demo/warehouse_replay.gif` in the outer project folder. It uses fixed policy seed 220 and demonstration episode seed 2110000000; it was not selected for a successful outcome. It is illustrative, separate from the final-test matrix.

`documentation/recovery_results/demo_ppo/warehouse_replay.gif` shows ordinary PPO (first policy seed 210) on that same predeclared demonstration episode. To record another replay without overwriting either:

```powershell
.\.venv\Scripts\python.exe -m recovery.demo --checkpoint runs/recovery_20261123/training/ppo_sparse/seed_210/final.pt --output ../documentation/recovery_results/my_new_demo
```

The replay command also accepts `--layout`, `--agents`, and `--seed`. These are illustrative user runs, not additions to the fixed test matrix or a basis for choosing a favorable test episode.

After all evaluations finish, `python -m recovery.complete` independently audits their episode counts and checkpoint/source hashes, exports CSV/Markdown/PNG tables and training evidence, and creates `documentation/Warehouse_Recovery_Results.zip`. The method notes in that folder explain the changed information/action contract and the learning ablations.

## Method references

- Schulman et al., PPO, 2017: https://arxiv.org/abs/1707.06347
- Sutton, Precup and Singh, temporal abstraction/options, 1999: https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf
- Sartoretti et al., PRIMAL, reinforcement and imitation in multi-agent pathfinding, 2019: https://arxiv.org/abs/1809.03531 (context for combining learning types, not a reproduced algorithm).

The assignment-distance penalty is a modified training objective. It is **not** claimed to be potential-based policy-invariant shaping.
