# Planner-assisted recovery: audited results

These are real simulator deliveries with an explicit A* navigation controller. The neural policy selects shelf tasks using global features. This is a separate hybrid method, not recovered decentralized primitive-action MAPPO.

Primary training task: small warehouse, two robots. Other map/team configurations are secondary tests without retraining. Every policy uses the same 30 reserved test episodes per configuration. Learned rows average three independent policies; heuristic rows have one 30-episode evaluation and no training-seed SD.

PPO and cost-aware PPO: 500,000 training joint steps/policy. Imitation only: 20,000 data-collection steps and 100 supervised epochs. Imitation + PPO: 520,000 total environment steps/policy, including imitation data collection. All learned evaluations use fixed final checkpoints and greedy task selection.

## Small warehouse, 2 robots

| Method | Deliveries | Episodes | Throughput ± SD | Per robot | Zero-delivery % | Blocked-forward % |
|---|---:|---:|---:|---:|---:|---:|
| Random tasks + A* | 1279 | 30 | 42.63 | 21.32 | 0.0 | 0.01 |
| Nearest tasks + A* | 1294 | 30 | 43.13 | 21.57 | 0.0 | 0.01 |
| Roundtrip heuristic + A* | 1099 | 30 | 36.63 | 18.32 | 0.0 | 0.01 |
| Untrained neural + A* | 3535 | 90 | 39.28 ± 1.70 | 19.64 | 0.0 | 0.01 |
| PPO + A* | 4158 | 90 | 46.20 ± 1.57 | 23.10 | 0.0 | 0.00 |
| Cost-aware PPO + A* | 4057 | 90 | 45.08 ± 1.74 | 22.54 | 0.0 | 0.01 |
| Imitation only + A* | 3904 | 90 | 43.38 ± 1.38 | 21.69 | 0.0 | 0.01 |
| Imitation + PPO + A* | 3990 | 90 | 44.33 ± 1.78 | 22.17 | 0.0 | 0.01 |

## Small warehouse, 4 robots

| Method | Deliveries | Episodes | Throughput ± SD | Per robot | Zero-delivery % | Blocked-forward % |
|---|---:|---:|---:|---:|---:|---:|
| Random tasks + A* | 2426 | 30 | 80.87 | 20.22 | 0.0 | 0.02 |
| Nearest tasks + A* | 2634 | 30 | 87.80 | 21.95 | 0.0 | 0.02 |
| Roundtrip heuristic + A* | 2513 | 30 | 83.77 | 20.94 | 0.0 | 0.02 |
| Untrained neural + A* | 7301 | 90 | 81.12 ± 2.62 | 20.28 | 0.0 | 0.02 |
| PPO + A* | 7746 | 90 | 86.07 ± 2.07 | 21.52 | 0.0 | 0.02 |
| Cost-aware PPO + A* | 7742 | 90 | 86.02 ± 0.74 | 21.51 | 0.0 | 0.02 |
| Imitation only + A* | 7843 | 90 | 87.14 ± 0.63 | 21.79 | 0.0 | 0.03 |
| Imitation + PPO + A* | 7876 | 90 | 87.51 ± 0.62 | 21.88 | 0.0 | 0.03 |

## Medium warehouse, 2 robots

| Method | Deliveries | Episodes | Throughput ± SD | Per robot | Zero-delivery % | Blocked-forward % |
|---|---:|---:|---:|---:|---:|---:|
| Random tasks + A* | 1082 | 30 | 36.07 | 18.03 | 0.0 | 0.00 |
| Nearest tasks + A* | 1129 | 30 | 37.63 | 18.82 | 0.0 | 0.00 |
| Roundtrip heuristic + A* | 1119 | 30 | 37.30 | 18.65 | 0.0 | 0.00 |
| Untrained neural + A* | 3166 | 90 | 35.18 ± 2.41 | 17.59 | 0.0 | 0.00 |
| PPO + A* | 3527 | 90 | 39.19 ± 0.99 | 19.59 | 0.0 | 0.00 |
| Cost-aware PPO + A* | 3573 | 90 | 39.70 ± 1.19 | 19.85 | 0.0 | 0.00 |
| Imitation only + A* | 3564 | 90 | 39.60 ± 0.88 | 19.80 | 0.0 | 0.00 |
| Imitation + PPO + A* | 3543 | 90 | 39.37 ± 0.25 | 19.68 | 0.0 | 0.00 |

## Medium warehouse, 4 robots

| Method | Deliveries | Episodes | Throughput ± SD | Per robot | Zero-delivery % | Blocked-forward % |
|---|---:|---:|---:|---:|---:|---:|
| Random tasks + A* | 2014 | 30 | 67.13 | 16.78 | 0.0 | 0.01 |
| Nearest tasks + A* | 2103 | 30 | 70.10 | 17.52 | 0.0 | 0.01 |
| Roundtrip heuristic + A* | 2034 | 30 | 67.80 | 16.95 | 0.0 | 0.01 |
| Untrained neural + A* | 6009 | 90 | 66.77 ± 2.51 | 16.69 | 0.0 | 0.01 |
| PPO + A* | 6409 | 90 | 71.21 ± 1.40 | 17.80 | 0.0 | 0.01 |
| Cost-aware PPO + A* | 6431 | 90 | 71.46 ± 0.54 | 17.86 | 0.0 | 0.01 |
| Imitation only + A* | 6191 | 90 | 68.79 ± 1.42 | 17.20 | 0.0 | 0.01 |
| Imitation + PPO + A* | 6192 | 90 | 68.80 ± 0.88 | 17.20 | 0.0 | 0.01 |

## Large warehouse, 2 robots

| Method | Deliveries | Episodes | Throughput ± SD | Per robot | Zero-delivery % | Blocked-forward % |
|---|---:|---:|---:|---:|---:|---:|
| Random tasks + A* | 1012 | 30 | 33.73 | 16.87 | 0.0 | 0.00 |
| Nearest tasks + A* | 1080 | 30 | 36.00 | 18.00 | 0.0 | 0.00 |
| Roundtrip heuristic + A* | 980 | 30 | 32.67 | 16.33 | 0.0 | 0.00 |
| Untrained neural + A* | 2832 | 90 | 31.47 ± 1.62 | 15.73 | 0.0 | 0.00 |
| PPO + A* | 3078 | 90 | 34.20 ± 2.18 | 17.10 | 0.0 | 0.00 |
| Cost-aware PPO + A* | 3373 | 90 | 37.48 ± 0.69 | 18.74 | 0.0 | 0.00 |
| Imitation only + A* | 3219 | 90 | 35.77 ± 0.17 | 17.88 | 0.0 | 0.00 |
| Imitation + PPO + A* | 3246 | 90 | 36.07 ± 0.40 | 18.03 | 0.0 | 0.01 |

## Large warehouse, 4 robots

| Method | Deliveries | Episodes | Throughput ± SD | Per robot | Zero-delivery % | Blocked-forward % |
|---|---:|---:|---:|---:|---:|---:|
| Random tasks + A* | 1939 | 30 | 64.63 | 16.16 | 0.0 | 0.01 |
| Nearest tasks + A* | 2006 | 30 | 66.87 | 16.72 | 0.0 | 0.01 |
| Roundtrip heuristic + A* | 1982 | 30 | 66.07 | 16.52 | 0.0 | 0.00 |
| Untrained neural + A* | 5719 | 90 | 63.54 ± 2.07 | 15.89 | 0.0 | 0.01 |
| PPO + A* | 6005 | 90 | 66.72 ± 1.56 | 16.68 | 0.0 | 0.01 |
| Cost-aware PPO + A* | 6028 | 90 | 66.98 ± 1.37 | 16.74 | 0.0 | 0.01 |
| Imitation only + A* | 6083 | 90 | 67.59 ± 0.83 | 16.90 | 0.0 | 0.01 |
| Imitation + PPO + A* | 6109 | 90 | 67.88 ± 0.16 | 16.97 | 0.0 | 0.01 |

## Learning ablations

These compare paired policy seeds on identical episode seeds. A positive delta means higher mean throughput after learning. No statistical significance claim is made from three policies.

| Warehouse | Robots | Comparison | Mean throughput delta ± seed SD |
|---|---:|---|---:|
| small | 2 | PPO + A* minus Untrained neural + A* | +6.92 ± 3.24 |
| small | 2 | Cost-aware PPO + A* minus Untrained neural + A* | +5.80 ± 3.39 |
| small | 2 | Imitation + PPO + A* minus Imitation only + A* | +0.96 ± 1.88 |
| small | 4 | PPO + A* minus Untrained neural + A* | +4.94 ± 4.66 |
| small | 4 | Cost-aware PPO + A* minus Untrained neural + A* | +4.90 ± 3.20 |
| small | 4 | Imitation + PPO + A* minus Imitation only + A* | +0.37 ± 0.37 |
| medium | 2 | PPO + A* minus Untrained neural + A* | +4.01 ± 3.40 |
| medium | 2 | Cost-aware PPO + A* minus Untrained neural + A* | +4.52 ± 3.37 |
| medium | 2 | Imitation + PPO + A* minus Imitation only + A* | -0.23 ± 1.13 |
| medium | 4 | PPO + A* minus Untrained neural + A* | +4.44 ± 2.82 |
| medium | 4 | Cost-aware PPO + A* minus Untrained neural + A* | +4.69 ± 3.01 |
| medium | 4 | Imitation + PPO + A* minus Imitation only + A* | +0.01 ± 0.75 |
| large | 2 | PPO + A* minus Untrained neural + A* | +2.73 ± 2.63 |
| large | 2 | Cost-aware PPO + A* minus Untrained neural + A* | +6.01 ± 2.10 |
| large | 2 | Imitation + PPO + A* minus Imitation only + A* | +0.30 ± 0.35 |
| large | 4 | PPO + A* minus Untrained neural + A* | +3.18 ± 1.08 |
| large | 4 | Cost-aware PPO + A* minus Untrained neural + A* | +3.43 ± 2.02 |
| large | 4 | Imitation + PPO + A* minus Imitation only + A* | +0.29 ± 0.91 |

## Interpretation limits

- Throughput is verified deliveries per 1,000 joint steps; per-robot throughput divides by team size.
- Zero-delivery percentage measures episodes without any delivery, not full-task completion.
- Blocked-forward percentage uses forward attempts as the denominator; it is not a collision or deadlock rate.
- Raw delivery totals use different evaluation exposures: compare throughput rather than totals between heuristic and learned rows.
- Any gain from adding planning cannot be attributed to PPO. Compare PPO against untrained and heuristic selectors, and imitation + PPO against imitation only.
- The original local primitive-action MARL failures remain part of the project evidence. The new controller has a different information/action contract and larger training budget.
