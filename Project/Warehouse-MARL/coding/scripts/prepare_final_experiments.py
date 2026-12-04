"""Register bounded final experiments before observing any of their test results."""

from copy import deepcopy
from pathlib import Path

from warehouse_marl.expanded import plan, read
from warehouse_marl.utils import utc_now, write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/final_results_20261123"


def main():
    if ROOT.exists():
        raise FileExistsError("Final protocol already registered; do not overwrite")
    spec = deepcopy(read(CODING / "configs/warehouse_study.json"))
    spec.update(seeds=[80, 81, 82], test_episodes=30, test_seed_offset=100000)
    spec["training"].update(
        total_steps=100000,
        epsilon_anneal_steps=80000,
        replay_capacity=64,
        eval_interval=50000,
        validation_episodes=5,
        checkpoint_interval=50000,
    )
    target = CODING / "configs/final_warehouse_study_20261123.json"
    write_json(target, spec)
    registered = plan(target, ROOT / "warehouse_comparison")
    write_json(
        ROOT / "protocol.json",
        dict(
            registered_at=utc_now(),
            scope="Simulation only; no hardware, gateway or TLS work",
            purpose="Complete a bounded final comparison across all new warehouse scenario axes",
            primary_study="warehouse_comparison",
            expected_runs=registered["expected_runs"],
            training_steps=registered["training_steps"],
            test_episodes_per_policy=30,
            primary_checkpoint="final fixed-budget checkpoint, greedy for every algorithm",
            secondary="MAPPO stochastic evaluation on the same reserved test episodes, labelled separately; no best-mode selection",
            seeds=[80, 81, 82],
            budget_note="100k-step comparison is separate from the unrun 500k-step November 2 plan. Budgets chosen for final-review compute, not test performance.",
            replay_note="64 complete episodes for replay methods, chosen for 16 GB host RAM. MAPPO uses on-policy rollouts and no replay.",
            task_note="Four requested shelves on every warehouse task, including two-robot tasks. No reward shaping, expert data or policy action masking.",
            reporting="All 108 runs retained; report per matched scenario, mean and sample SD across three training seeds; do not pool unlike maps, observation ranges or robot counts.",
            interpretation="Zero results remain valid negative findings. Do not claim reliable coordination, algorithm superiority or generalization without evidence.",
            historic_results="Audit and retain earlier 18-run small-map study, original-map comparison and negative tuning results separately.",
            source_sha256=registered["source_sha256"],
        ),
    )
    print(
        f"Registered {registered['expected_runs']} runs, {registered['training_steps']:,} training steps"
    )


if __name__ == "__main__":
    main()
