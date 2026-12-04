# Warehouse Robot Coordination with Reinforcement Learning

An M.Tech reinforcement-learning course project exploring robot coordination in
simulated warehouses. It includes original **IQL, VDN, curriculum VDN, QMIX and
MAPPO** experiments, followed by a **planner-assisted PPO shelf-task selector**.

The revised system learns **which requested shelf to serve**. An explicit A*
planner handles navigation; this is not learned primitive-action navigation or
decentralized MAPPO.

## Demo

![Two robots collecting and delivering shelves in the RWARE warehouse](assets/warehouse_replay.gif)

This replay uses ordinary PPO with explicit A* navigation in the small warehouse
with two robots: **54 deliveries in 1,000 simulator steps**. It uses policy seed
210 and a demonstration episode seed declared before inspecting its outcome.
It illustrates behavior and is **not the average test result**. The checkpoint,
[metadata](assets/summary.json), [step trace](assets/trace.json) and
[task decisions](assets/decisions.json) are included.

## How it works

1. **RWARE** simulates robots, shelves, delivery bays and warehouse movement rules.
2. **Gymnasium** supplies the environment interface used to reset and step RWARE.
3. The dispatcher builds 12 features for each available shelf and reserves tasks.
4. A shared **PPO actor** scores shelf candidates; a critic supports training.
5. An orientation-aware **A*** planner executes movement, pickup, delivery and return.
6. Evaluation records actual deliveries, throughput, zero-delivery episodes and
   blocked-forward attempts.

Requests are replenished after delivery. An episode is a fixed operating window
of 1,000 simultaneous team steps, rather than a finite order list that ends after
one delivery. Training data comes from simulator interaction; no external dataset
is required.

## Results

The longer study trained **three independent PPO policies for 5,000 episodes
each**, totaling 15 million training joint steps. Training used the small
14 × 16 warehouse, two robots and four active requests. Validation selected the
5,000-episode checkpoint; it was evaluated on **50 fresh test episodes per policy**.
Controls used the same test episode seeds and the same navigation planner.

| Condition | Deliveries per 1,000 joint steps |
|---|---:|
| **PPO, 5,000 episodes** | **49.07 ± 0.62** |
| Nearest-shelf assignment | 45.62 |
| Uniform random shelf assignment | 42.68 |
| Estimated round-trip-cost assignment | 41.88 |
| Untrained neural selector | 41.75 ± 1.73 |

The ± value is sample SD across three policy-seed means, not a confidence interval.
Heuristics have no training-seed SD. PPO's observed test mean was 17.5% above its
untrained initialization and 7.6% above nearest-shelf assignment. These are mean
differences, not statistical-significance claims. All these conditions had 0%
zero-delivery episodes; that does not mean every requested task was completed.

![Validation throughput at every 1,000 training episodes](results/long_ppo_small/validation_learning_curve.png)

Validation throughput was **43.71, 46.09, 44.33, 44.48, 44.90 and 46.60** at
0–5,000 episodes. Learning was not monotonic. Every point uses the same 30
validation episodes per policy; this curve is distinct from the fresh final test.

- [Longer-study results and protocol](results/long_ppo_small/RESULTS.md)
- [Final aggregate results](results/long_ppo_small/FINAL_RESULTS.json)
- [Audit record](results/long_ppo_small/AUDIT.json)
- [Earlier six-configuration comparison](results/recovery/RESULTS.md)

The earlier comparison covers small/medium/large maps with two/four robots and
eight selector/control conditions. It is a separate cohort with different
training budgets and evaluation seeds. Heuristics win some configurations;
the small-warehouse follow-up does not establish superiority on larger maps.
Original primitive-action MARL experiments are retained in the code, but changing
the decision and observation abstraction prevents an isolated PPO-versus-MAPPO
performance claim.

## Setup

Commands below start from this project's folder,
`Project/Warehouse-MARL`, after cloning the repository. Python 3.10 was used for
the recorded experiments. A GPU is optional for the PPO selector and demo.

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux/macOS
source .venv/bin/activate
```

Install the code and test dependencies, then enter the code folder:

```bash
python -m pip install --upgrade pip
python -m pip install -e "./coding[dev]"
cd coding
```

`coding/requirements.txt` records simulator and analysis-library versions from
the experiment machine. The editable installation installs the declared package
dependencies, including PyTorch. Exact numerical reproduction also depends on
the installed versions and execution platform.

## Run the supplied trained policy

All commands below run from `coding/`. Use new output folders for each run.

```bash
python -m recovery.evaluate --checkpoint pretrained/ppo_sparse/seed_210/final.pt --layout warehouse_small --agents 2 --episodes 30 --seed-start 2100000000 --output runs/demo_evaluation
```

Run a matched heuristic control with the same episode seeds:

```bash
python -m recovery.evaluate --heuristic nearest --layout warehouse_small --agents 2 --episodes 30 --seed-start 2100000000 --output runs/nearest_evaluation
```

Record a new GIF and its trace using the supplied demonstration checkpoint:

```bash
python -m recovery.demo --checkpoint pretrained/ppo_sparse/seed_210/final.pt --seed 2110000000 --output runs/my_demo
```

The bundled checkpoint is the **500-episode demonstration policy**, not one of
the later 5,000-episode policies. The larger training runs and full checkpoint
collection are not bundled. The later study's aggregate and episode-level test
records are included under `results/long_ppo_small/`.

## Train and test

Train a new PPO selector; this example is a short pipeline check, not a repeat
of the reported 5,000-episode study:

```bash
python -m recovery.learn --seed 230 --episodes 16 --output runs/my_ppo_check
python -m pytest -q
```

For staged training with optimizer/RNG checkpoint resumption:

```bash
python -m recovery.long_training --seed 310 --target 1000 --output runs/my_long_ppo
python -m recovery.long_training --seed 310 --target 2000 --output runs/my_long_ppo --resume
```

Continue with targets 3000, 4000 and 5000 in the same manner. This is one policy;
the recorded study used seeds 310, 311 and 312. The complete registered study
driver, `python -m recovery.long_study`, implements the three-seed study,
1,000-episode continuation gate, validation selection and fresh final tests.
That batch driver includes a **Windows-specific** sleep-prevention call and
writes to a date-named run folder; it must start with a fresh destination.
The individual training/evaluation commands do not use that Windows call.

For the original algorithms:

```bash
python -m warehouse_marl --help
python -m warehouse_marl train --config configs/pilot.json --condition vdn --output runs/my_vdn
```

See [the warehouse experiment notes](coding/MAPPO_WAREHOUSE.md) and
[expanded-study notes](coding/EXPANDED_STUDY.md) for historical algorithm and
configuration commands. Those notes describe earlier studies, not the revised
PPO results above.

## Code guide

| File | Responsibility |
|---|---|
| `coding/recovery/learn.py` | PPO actor/critic, clipped update and evaluation |
| `coding/recovery/dispatch.py` | Shelf features, action masking, assignment and rewards |
| `coding/recovery/planner.py` | A* routes and the pickup/delivery/return controller |
| `coding/recovery/guided.py` | Imitation-only and imitation-assisted PPO branch |
| `coding/recovery/long_training.py` | Resumable staged PPO training |
| `coding/recovery/long_study.py` | Three-seed study, validation gate and final test |
| `coding/warehouse_marl/learner.py` | IQL, VDN and QMIX learning integration |
| `coding/warehouse_marl/mixers.py` | QMIX monotonic mixing network |
| `coding/warehouse_marl/mappo.py` | Original recurrent MAPPO implementation |
| `coding/warehouse_marl/environment.py` | Gymnasium/RWARE wrapper and delivery accounting |
| `coding/tests/` | Algorithm, environment and reproducibility checks |

Only the source, selected result evidence, one small demo checkpoint and replay
assets are included. Virtual environments, full experiment run directories,
college reports and presentations are excluded. RWARE is installed as a
dependency rather than copied into this project.

## References

- Schulman et al., “Proximal Policy Optimization Algorithms,” 2017:
  https://arxiv.org/abs/1707.06347
- Yu et al., “The Surprising Effectiveness of PPO in Cooperative Multi-Agent
  Games,” NeurIPS, 2022: https://arxiv.org/abs/2103.01955
- Rashid et al., “QMIX: Monotonic Value Function Factorisation for Deep
  Multi-Agent Reinforcement Learning,” ICML, 2018:
  https://proceedings.mlr.press/v80/rashid18a.html
- RWARE simulator: https://github.com/semitable/robotic-warehouse
- Gymnasium: https://gymnasium.farama.org/
