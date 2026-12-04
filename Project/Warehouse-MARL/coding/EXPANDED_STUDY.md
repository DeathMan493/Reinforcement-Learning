# Expanded warehouse coordination study

This guide records the earlier extension stage. The current training defaults
are described in [MAPPO_WAREHOUSE.md](MAPPO_WAREHOUSE.md). Historical registered
source freezes remain unchanged; use their snapshot for reproduction, or an
explicit fresh output directory to run their configurations with newer code.

Implemented: the first four extensions—multiple layouts, two/four robots,
observation-range comparisons, and QMIX. Communication learning was the fifth
row in the earlier table and is outside this implementation.

| Extension | Implementation |
|---|---|
| Layouts | Open, aisles, and shelf-defined bottleneck; all 7×9, 12 shelf cells, two goals |
| Team scaling | Two or four robots, with the matching registered RWARE environment |
| Observability | Sensor radii one and two; local observation dimensions 71 and 183 |
| Value decomposition | QMIX alongside IQL, VDN, and curriculum VDN |

## Research design

**3 layouts × 2 team sizes × 2 sensor ranges × 4 methods × 3 seeds = 144 runs.**
Seeds 60–62, 100,000 joint training steps per run, and 50 matching test episodes
per policy. Total training budget: 14,400,000 joint steps, excluding validation
and testing. This is a configured study, not a completed 144-run result.

Curriculum VDN retains the four-to-two request curriculum and replay reset at
30% of the budget. IQL, VDN, and QMIX use two requests throughout. The same
actor architecture, optimizer settings, and team-delivery reward are used.
QMIX additionally has its mixer and privileged training state.

## QMIX implementation

The project implementation follows [Rashid et al., ICML 2018](https://proceedings.mlr.press/v80/rashid18a.html):
nonnegative state-conditioned mixing weights, ELU hidden activation, and
state-dependent biases. The [reference architecture](https://github.com/oxwhirl/pymarl/blob/master/src/modules/mixers/qmix.py)
was inspected; this is not a new algorithm or a published-score reproduction.

Local actors receive observations, previous actions, and agent identity—no
global state. Only the training mixer uses occupancy, requests, goals, static
highways, and robot positions/orientations/load status. State dimensions are
329 for two robots and 343 for four. Replay stores aligned T+1 states. Double-Q
targets, padding masks, termination/truncation handling, Adam, clipping, target
updates, and resumable checkpoints include the mixer. Evaluation needs only
the local actor. Tests check monotonicity and exact CPU checkpoint continuation.

## Commands

Run from `coding` with the existing virtual environment:

```powershell
# Progress of the accepted integration matrix
.\.venv\Scripts\python.exe -m warehouse_marl.expanded status --root runs/expanded_final_smoke_20261102

# Inspect the registered research plan without starting training
.\.venv\Scripts\python.exe -m warehouse_marl.expanded plan --spec configs/expanded_study.json --output runs/expanded_study_current

# Full study, with completed replay compaction to conserve disk space
.\.venv\Scripts\python.exe scripts/run_expanded_study.py --spec configs/expanded_study.json --output runs/expanded_study_current --workers 1

# Continue incomplete jobs from their own last.pt
.\.venv\Scripts\python.exe scripts/run_expanded_study.py --spec configs/expanded_study.json --output runs/expanded_study_current --workers 1 --resume

# Analyze the completed research matrix
.\.venv\Scripts\python.exe -m warehouse_marl.expanded analyze --root runs/expanded_study_current
```

The full research matrix has **not started**. A separate 100,000-step QMIX
feasibility pilot, seed 63, completed on CUDA; all greedy validation points had
zero deliveries. This is successful software execution, not learned coordination.
No parameter was changed using research test results.

The pilot preserves its development source hashes. The accepted integration
matrix uses one final frozen source version. Earlier development attempts under
`expanded_smoke_20261102` and `expanded_smoke_verified_20261102` fail the source
freeze check after development changes; they are not accepted study evidence.

## Storage and recovery

Only about 24 GB was free on E: during implementation. The wrapper verifies that
a completed `last.pt` and `final.pt` have identical actor/mixer weights, config,
step count and update count; it records checksums and removes only the completed
replay checkpoint. Final policies, snapshots and all metrics remain. Interrupted
runs keep resumable replay. Historical study folders are never compacted.

Use `--keep-completed-replay` to retain everything if sufficient space is
available. The raw `warehouse_marl.expanded run` command also retains replay.
Concurrent runners are blocked by `runner.lock`. After a hard process kill,
verify that its recorded process is no longer running before removing a stale
lock. Do not resume while another process is writing the same job. Changing
registered settings or source requires a new study output directory.

## Outputs

Each scenario/method/seed has its own `jobs/` folder with training/validation
records, snapshots, `final.pt`, and per-episode tests. Each scenario has a matched
random baseline. Test summaries include checkpoint SHA-256. Analysis writes:

- `analysis/per_seed.csv`, `per_scenario.csv`, `results.json`, and `RESULTS.md`.
- `analysis/throughput_by_scenario.png` and `throughput_per_robot.png`.
- `analysis/warehouse_layouts.png`, including the separate held-out map.

Means and SD are computed across trained policies within each matched scenario.
The integration matrix uses 500 steps and shortened horizons; its scores and
plots are explicitly labelled software checks, not evidence of learning.

## Held-out layout transfer

Retraining per layout measures robustness across scenarios, not zero-shot
generalization. A fourth map is excluded from the training matrix. This command
changes only layout, preserves team/view dimensions, disables learning, and
records the source and target configurations:

```powershell
.\.venv\Scripts\python.exe -m warehouse_marl.expanded transfer --checkpoint runs/extensions_20261102/qmix_pilot/final.pt --target-layout heldout --episodes 50 --seed-offset 31000 --output runs/my_heldout_transfer
```

A three-episode functionality check under `runs/extensions_20261102/heldout_transfer`
made zero deliveries and is not evidence of successful transfer. A research
comparison should evaluate every training seed on matching target episodes,
without using target test results for model selection.

## Interpretation and historical compatibility

- Report team throughput and throughput per robot. Four robots generate more
  robot actions per joint step; normalization does not remove all team effects.
- Observation range changes information and actor input size. Actor/mixer
  parameter counts are recorded; the conditions are not parameter-count matched.
- Maps match dimensions, shelf count, goals, and initial road connectivity, but
  shelf-goal distances differ. Movable shelves define the bottleneck; it is not
  an immutable wall. Do not attribute every difference solely to congestion.
- Blocked moves include shelves, boundaries and robot interference. They are
  not a pure collision/deadlock metric. RWARE supplies physical conflict resolution.
- Original results remain unchanged. The pre-extension implementation is saved
  in `source_snapshots/pre_extensions_20261102/`. Before/after CPU checks reproduce
  identical IQL/VDN weights and non-timing training records.
- Historical source-freeze receipts describe their original pipeline. Do not
  replace them by rerunning historical completion recorders against new code.

Simulator: [RWARE](https://github.com/semitable/robotic-warehouse).
