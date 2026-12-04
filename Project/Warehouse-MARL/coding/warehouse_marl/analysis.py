"""Plots and seed-level summaries. Evaluation episodes never masquerade as training seeds."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .utils import write_json


def read_csv(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def analyze(root, output=None, additional_roots=()):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    if additional_roots and output is None:
        raise ValueError("Combined analysis requires a separate output directory")
    roots = [root, *(Path(path) for path in additional_roots)]
    output = Path(output) if output else root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    runs, groups, signatures = [], defaultdict(list), set()
    seen_seeds, test_specs = set(), set()
    for path in sorted(path for directory in roots for path in directory.rglob("manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "condition" not in manifest:
            continue
        run = path.parent
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        identity = (cfg["condition"], cfg["seed"])
        if identity in seen_seeds:
            raise ValueError(
                "Duplicate method/training seed: do not treat repeated runs as independent seeds"
            )
        seen_seeds.add(identity)
        # Reject accidentally pooling different tasks/budgets/hyperparameters.
        signature = {k: v for k, v in cfg.items() if k not in ("condition", "seed", "device")}
        signatures.add(json.dumps(signature, sort_keys=True))
        if len(signatures) > 1:
            raise ValueError(
                "Incompatible experiment settings under root; analyze one matched suite at a time"
            )
        records = read_csv(run / "validation.csv")
        if records:
            groups[cfg["condition"]].append(records)
        test_file = run / "test_evaluation" / "summary.json"
        test = json.loads(test_file.read_text(encoding="utf-8")) if test_file.exists() else None
        if test:
            if (
                manifest["status"] != "completed"
                or test.get("policy") != cfg["condition"]
                or test.get("training_seed") != cfg["seed"]
                or test.get("training_steps") != cfg["total_steps"]
                or manifest.get("completed_steps") != cfg["total_steps"]
            ):
                raise ValueError(
                    f"Test results do not match the completed final-budget policy: {run}"
                )
            test_specs.add(
                json.dumps(
                    {k: test[k] for k in ("split", "seed_list", "environment")}, sort_keys=True
                )
            )
            if len(test_specs) > 1 or test["split"] != "test":
                raise ValueError(
                    "All final comparisons require identical held-out test seeds and tasks"
                )
        runs.append(
            dict(
                path=str(run),
                condition=cfg["condition"],
                seed=cfg["seed"],
                status=manifest["status"],
                steps=manifest.get("completed_steps", 0),
                updates=manifest.get("updates", 0),
                training_wall_seconds=manifest.get("wall_seconds", 0),
                test=test,
            )
        )
    if not runs:
        raise ValueError(f"No training runs found under {root}")
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140}
    )
    colors = {
        "iql": "#3366cc",
        "vdn": "#159576",
        "vdn_curriculum": "#a44dbe",
        "qmix": "#d17a17",
        "mappo": "#b33951",
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for condition, per_seed in sorted(groups.items()):
        common = set.intersection(*[{int(r["step"]) for r in records} for records in per_seed])
        for records in per_seed:
            ax.plot(
                [int(r["step"]) for r in records],
                [float(r["deliveries_per_1000_steps"]) for r in records],
                color=colors[condition],
                alpha=0.2,
                linewidth=1,
            )
        if common:
            xs = sorted(common)
            values = np.array(
                [
                    [
                        float(
                            next(
                                r["deliveries_per_1000_steps"]
                                for r in records
                                if int(r["step"]) == x
                            )
                        )
                        for x in xs
                    ]
                    for records in per_seed
                ]
            )
            mean = values.mean(0)
            std = values.std(0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
            ax.plot(
                xs, mean, color=colors[condition], label=f"{condition} (n={len(per_seed)} seeds)"
            )
            ax.fill_between(xs, mean - std, mean + std, alpha=0.12, color=colors[condition])
    ax.set(
        xlabel="Training joint environment steps",
        ylabel="Validation deliveries / 1,000 steps",
        title="Standard-task validation (mean ± SD across training seeds)",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png")
    plt.close(fig)
    aggregates = {}
    for condition in sorted({r["condition"] for r in runs}):
        tested = [r for r in runs if r["condition"] == condition and r["test"] is not None]
        if not tested:
            continue
        # All runs must be evaluated on identical episode seeds, split, and task.
        specs = {
            json.dumps(
                {k: r["test"][k] for k in ("split", "seed_list", "environment")}, sort_keys=True
            )
            for r in tested
        }
        if len(specs) != 1 or tested[0]["test"]["split"] != "test":
            raise ValueError("Final aggregation requires matching held-out test evaluations")
        vals = np.array([r["test"]["deliveries_per_1000_steps"] for r in tested])
        aggregates[condition] = dict(
            training_seeds=[r["seed"] for r in tested],
            n_training_seeds=len(tested),
            mean_deliveries_per_1000_steps=float(vals.mean()),
            std_across_training_seeds=float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            mean_zero_delivery_rate=float(
                np.mean([r["test"]["zero_delivery_episode_rate"] for r in tested])
            ),
            mean_training_minutes=float(np.mean([r["training_wall_seconds"] for r in tested]) / 60),
        )
    if aggregates:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = list(aggregates)
        ax.bar(
            labels,
            [aggregates[k]["mean_deliveries_per_1000_steps"] for k in labels],
            yerr=[aggregates[k]["std_across_training_seeds"] for k in labels],
            color=[colors[k] for k in labels],
            capsize=5,
        )
        baseline = root / "random_baseline" / "summary.json"
        if baseline.exists():
            baseline_result = json.loads(baseline.read_text(encoding="utf-8"))
            baseline_spec = json.dumps(
                {k: baseline_result[k] for k in ("split", "seed_list", "environment")},
                sort_keys=True,
            )
            if baseline_spec not in test_specs:
                raise ValueError(
                    "Random baseline task/seeds differ from the final policy evaluations"
                )
            random_score = baseline_result["deliveries_per_1000_steps"]
            ax.axhline(random_score, linestyle="--", color="#555555", label="Random baseline")
            ax.legend()
        ax.set(
            ylabel="Test deliveries / 1,000 steps",
            title="Final held-out performance (training-seed SD)",
        )
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / "final_throughput.png")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for run in runs:
        rows = read_csv(Path(run["path"]) / "training.csv")
        loss_rows = [r for r in rows if r["loss"]]
        if loss_rows:
            axes[0].plot(
                [int(r["step"]) for r in loss_rows],
                [float(r["loss"]) for r in loss_rows],
                color=colors[run["condition"]],
                alpha=0.5,
            )
        if rows:
            # Rolling mean is descriptive; validation remains the performance comparison.
            vals = np.array([float(r["deliveries_per_1000_steps"]) for r in rows])
            window = min(10, len(vals))
            smoothed = np.convolve(vals, np.ones(window) / window, mode="valid")
            axes[1].plot(
                [int(r["step"]) for r in rows][window - 1 :],
                smoothed,
                color=colors[run["condition"]],
                alpha=0.5,
            )
    axes[0].set(
        title="Training objectives (not directly comparable across methods)",
        xlabel="Joint steps",
        ylabel="Objective value",
    )
    axes[1].set(
        title="Exploratory training deliveries (rolling mean)",
        xlabel="Joint steps",
        ylabel="Deliveries / 1,000 steps",
    )
    fig.tight_layout()
    fig.savefig(output / "training_diagnostics.png")
    plt.close(fig)
    write_json(output / "results.json", dict(runs=runs, aggregate_test_results=aggregates))
    with (output / "run_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "condition",
            "seed",
            "status",
            "steps",
            "updates",
            "training_wall_seconds",
            "test_deliveries_per_1000_steps",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {k: run[k] for k in fields[:-1]}
                | {fields[-1]: run["test"]["deliveries_per_1000_steps"] if run["test"] else ""}
            )
    lines = [
        "# Experiment results",
        "",
        "These are measured results for the configurations in this folder.",
        "A short smoke test establishes software behavior, not successful warehouse learning.",
        "",
        "| Method | Training seeds | Test deliveries / 1,000 steps (mean ± SD) | Zero-delivery rate |",
        "|---|---:|---:|---:|",
    ]
    for method, a in aggregates.items():
        lines.append(
            f"| {method} | {a['n_training_seeds']} | {a['mean_deliveries_per_1000_steps']:.3f} ± {a['std_across_training_seeds']:.3f} | {a['mean_zero_delivery_rate']:.1%} |"
        )
    lines += [
        "",
        "SD is across trained policies, not evaluation episodes. Validation seeds were used",
        "for learning curves; test seeds are reserved for final evaluation. Training seed counts",
        "are shown above. One map supports a limited comparison, not a general algorithm ranking.",
        "",
        "Blocked forward moves include walls, shelves, and robot interference; they are not",
        "a pure collision or deadlock metric. RWARE's movement rules provide physical conflict resolution.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(output=str(output), runs=len(runs), aggregate_test_results=aggregates)
