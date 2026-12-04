# MAPPO and warehouse-scale layouts

This is the current warehouse training setup. Earlier 5×5 and 7×9 experiments
remain historical studies; their files and results have not been replaced.

## Larger warehouse maps

| Map | Rows × columns | Shelf locations | Delivery bays |
|---|---:|---:|---:|
| warehouse_small | 14×16 | 84 | 2 |
| warehouse_medium | 20×16 | 140 | 2 |
| warehouse_large | 20×22 | 200 | 2 |

The maps follow the aisle/staging convention of RWARE's native parameterized
generator: paired rack columns, service aisles, cross-aisles, a delivery row,
and open staging lanes near the bays. Tests compare the generated small map
against native RWARE highways and goal positions. Roads are connected and
every shelf location has road access.

These are warehouse-style grid abstractions, not floor plans collected from a
physical facility. Shelf blocks, not permanent walls, constrain loaded robots.
Shelf movements may change accessibility. The legacy RWARE registry ID selects
the robot count; the explicit layout determines the actual grid dimensions.

The new task uses four active requests, 1,000-step episodes, and sensor radii
one/two. Scaling the map does not itself improve learning. Rewards remain
actual requested-shelf deliveries, with one team reward per event. Old small-map
scores and new warehouse scores are different tasks and must not be pooled.

## MAPPO implementation

The new learner is a project implementation of recurrent MAPPO:

- A shared GRU actor takes each robot's local observations, previous action,
  and identity. Its outputs parameterize a categorical action distribution.
- A training-only centralized critic receives global state and agent identity.
  Critic/global state is never required to choose an action during evaluation.
- On-policy rollouts collect complete episodes with the current policy.
  They are discarded after the configured PPO epochs; there is no replay buffer.
- Generalized advantage estimation bootstraps time limits and budget truncations,
  but not true terminals. Advantages are normalized over valid samples.
- Recurrent minibatches contain whole episodes, with hidden states reset only at
  episode boundaries. Padded steps do not contribute to the loss.
- PPO clips the action-probability ratio and value update, includes an entropy
  bonus, and uses separate actor/critic optimizers and gradient clipping.
- Interruptions commit a full rollout and update before checkpointing. Actor,
  critic, optimizers, counters and RNGs support exact CPU continuation.

Defaults: actor learning rate 0.0003, critic rate 0.0005, four episodes per rollout,
five PPO epochs, two episodes per minibatch, clip bounds 0.2, GAE lambda 0.95,
entropy coefficient 0.01, shared actor hidden size 64, critic hidden size 128.
These are declared initial settings, not settings selected using test results.

This is an inspectable MAPPO variant, not the official implementation and not
a claim of reproducing its published benchmark scores. The inherited Q-learning
configuration fields remain for schema compatibility but do not enable epsilon
exploration, replay, target networks, or TD learning in MAPPO.

Reference: [Yu et al., The Surprising Effectiveness of PPO in Cooperative,
Multi-Agent Games](https://arxiv.org/abs/2103.01955).
Official implementation inspected: [marlbenchmark/on-policy](https://github.com/marlbenchmark/on-policy).

## Run commands

From `coding`:

```powershell
# Train a single MAPPO policy on the 14×16 warehouse (500,000 steps)
.\.venv\Scripts\python.exe -m warehouse_marl train --config configs/mappo_warehouse.json --output runs/my_warehouse_mappo

# Resume the same run, with exactly its saved configuration
.\.venv\Scripts\python.exe -m warehouse_marl train --resume runs/my_warehouse_mappo/last.pt --output runs/my_warehouse_mappo

# Deterministic evaluation on explicitly reserved test seeds
.\.venv\Scripts\python.exe -m warehouse_marl evaluate --checkpoint runs/my_warehouse_mappo/final.pt --episodes 50 --seed-offset 50000 --policy-mode greedy --output runs/my_warehouse_greedy_test

# Secondary stochastic-policy evaluation, clearly labelled separately
.\.venv\Scripts\python.exe -m warehouse_marl evaluate --checkpoint runs/my_warehouse_mappo/final.pt --episodes 50 --seed-offset 50000 --policy-mode stochastic --output runs/my_warehouse_stochastic_test

# Runtime probe: collect an on-policy episode and exercise actor/critic updates
.\.venv\Scripts\python.exe -m warehouse_marl doctor --config configs/mappo_warehouse.json --output runs/my_warehouse_runtime.json

# Inspect the full registered study without running it
.\.venv\Scripts\python.exe -m warehouse_marl.expanded plan --spec configs/warehouse_study.json --output runs/warehouse_study_20261102

# Full study, one worker by default, with completed checkpoint compaction
.\.venv\Scripts\python.exe scripts/run_expanded_study.py

# Continue the full study after an interruption
.\.venv\Scripts\python.exe scripts/run_expanded_study.py --resume
```

Use unused output directories for new training/evaluation. The runner refuses to
silently overwrite policies, reuse changed configurations, or combine source
versions. Historical registered plans require their original source snapshot;
new code should use the new warehouse plan or a fresh output directory.

## Controlled comparison

The main new research plan is **3 maps × 2 robot counts × 2 sensor ranges ×
3 algorithms × 3 seeds = 108 runs**. Algorithms are VDN, QMIX, and MAPPO;
seeds are 70–72. Each gets 500,000 training joint steps and 50 matched test
episodes per policy. This is 54 million training joint steps, excluding all
validation and test interactions. The full study is configured, not completed.

IQL and curriculum VDN remain available on the larger maps. The integration
matrix exercises all five methods over all 12 map/team/view scenarios. To add
them to the research matrix, define and register a new study/output before
looking at its test results; all five methods would give 180 runs.

Algorithm-specific overrides may change optimizer/PPO settings, but cannot
change the shared task, actor architecture, interaction budget or training seeds.
PPO and replay-based algorithms use different update/data-reuse schemes; equal
joint interactions are not equal optimizer updates or compute. Actor, critic,
and mixer parameter counts are recorded separately.

Primary matrix evaluations use final-budget checkpoints and greedy actions
for every method. MAPPO's stochastic behavior is a separate secondary result;
do not report only whichever mode or training seed has the highest test score.
Report per-scenario means/SD across training seeds, team throughput and throughput
per robot. Different map distances and observability also affect task difficulty.

## Verification and pilot records

Verified results: **75 tests passed** and all **60 integration cases** completed
with artifact audits passing. The 100,000-step CUDA pilot made nine exploratory
training deliveries, but its final policy made **zero deliveries in each of
the 10-episode greedy and stochastic validation evaluations**. The three-episode
rotation-transfer check also scored zero. These results do not demonstrate
learned coordination or an improvement over earlier methods. The 108-run,
54-million-training-step research study is registered but has not been run.
See [the recorded experiment notes](runs/mappo_warehouse_20261102/EXPERIMENT_NOTES.md)
and its machine-readable `COMPLETION.json` for the audited evidence.

- `runs/warehouse_smoke_20261102/`: 60 short integration configurations, not
  evidence of learned coordination or an algorithm ranking.
- `runs/mappo_warehouse_20261102/`: unit-test receipt, prospectively declared
  100,000-step seed-73 pilot, validation records, and implementation notes.
- `runs/warehouse_study_20261102/`: separate 108-run research plan.

The pilot is separate from the research training seeds and does not select
settings from test results. Training success, delivery performance and transfer
success are reported separately. A larger map or newer algorithm is not assumed
to outperform earlier methods.

## Held-out warehouse layout

`warehouse_heldout` rotates the small map and moves the bays to the opposite
edge; it is excluded from the training registry. It is a rotation-transfer test,
not an entirely new warehouse topology. No learning occurs during transfer.

```powershell
.\.venv\Scripts\python.exe -m warehouse_marl.expanded transfer --checkpoint runs/my_warehouse_mappo/final.pt --target-layout warehouse_heldout --policy-mode stochastic --episodes 50 --seed-offset 70000 --output runs/my_warehouse_transfer
```

## Resources and retained evidence

The implementation machine has about 16 GB RAM and a 6 GB laptop GPU. The long
study defaults to one worker because large-map replay checkpoints for QMIX/VDN
can be substantial. The runner verifies completed final and resumable weights
(including critic/mixer), records checksums, then removes only the completed
resumable checkpoint. Interrupted runs retain their checkpoint. Final policies,
validation snapshots and all metrics remain. MAPPO has no replay buffer.

Earlier code is preserved in `source_snapshots/pre_mappo_20261102/`. Existing
reports and presentation files have not been updated with these new experiments.
