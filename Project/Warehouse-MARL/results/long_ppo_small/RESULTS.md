# Longer PPO training: final experiment record

Status: **completed**. Completed 5,000 episodes per policy across three seeds, or 15,000,000 training joint steps in total.

Small 14 × 16 warehouse, two robots, four active requests, 1,000 steps per episode. Same continuous-replenishment task. PPO learns shelf assignments; navigation remains explicit A*.

## Validation learning curve

| Training episodes per policy | Deliveries / 1,000 joint steps ± seed SD | Zero-delivery episodes |
|---:|---:|---:|
| 0 | 43.71 ± 1.81 | 0.0% |
| 1,000 | 46.09 ± 1.32 | 0.0% |
| 2,000 | 44.33 ± 1.23 | 0.0% |
| 3,000 | 44.48 ± 1.20 | 0.0% |
| 4,000 | 44.90 ± 1.96 | 0.0% |
| 5,000 | 46.60 ± 2.34 | 0.0% |

Every row uses the same 30 validation episodes per policy. These are validation measurements, not independent final-test results. The SD describes differences across three policy-seed means; it is not a confidence interval.

Validation change from initialization to the last checkpoint: +2.89 deliveries / 1,000 steps (+6.6%).
Change from episode 1,000 to 5,000: +0.51. Longer training is not assumed to improve every checkpoint.

## Fresh final-test evaluation

Checkpoint selection used validation only. The initial, selected and fixed-final policies share the same 50 newly reserved test episodes; controls use the same episodes. Where validation selected episode 5,000, selected and fixed-final are the same checkpoint and evaluated once.

| Condition | Checkpoint episode | Deliveries / 1,000 steps ± seed SD | Zero-delivery episodes |
|---|---:|---:|---:|
| initial | 0 | 41.75 ± 1.73 | 0.0% |
| selected_validation | 5000 | 49.07 ± 0.62 | 0.0% |
| random | — | 42.68 | 0.0% |
| nearest | — | 45.62 | 0.0% |
| cost | — | 41.88 | 0.0% |

## Interpretation

- Throughput is actual verified deliveries per 1,000 simultaneous team steps. At least one delivery is not full completion of a finite batch.
- Algorithm selection was informed by earlier recovery results. Those earlier tests are development evidence for this follow-up; this follow-up uses new validation and final-test seeds.
- Do not compare an old 500-episode test score directly against this validation curve: the episode seeds and policy initializations differ.
- All measured increases, plateaus and decreases are retained. No smoothing or checkpoint omission is used to manufacture monotonic improvement.
- Higher delivery output from the hybrid system does not establish learned primitive navigation or a repaired original MAPPO policy.
