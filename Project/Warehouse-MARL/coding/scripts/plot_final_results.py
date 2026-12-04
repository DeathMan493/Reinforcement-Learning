"""Scientific result figures from audited records, with separate task cohorts."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plot_results(root, result=None):
    root = Path(root)
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    old = read(root / "historical_audit.json")
    fig, ax = plt.subplots(figsize=(8.2, 5))
    labels = ["IQL", "VDN", "Curriculum VDN"]
    for index, (method, color) in enumerate(
        zip(["iql", "vdn", "vdn_curriculum"], ["#225ea8", "#d95f0e", "#238b45"], strict=True)
    ):
        value = old["small_map"][method]
        # Sort by actual training seed; two cohorts remain identifiable in raw records.
        data = sorted(
            (r for r in old["per_seed"] if r["method"] == method), key=lambda r: r["seed"]
        )
        x = index + np.linspace(-0.13, 0.13, len(data))
        ax.scatter(
            x,
            [r["throughput"] for r in data],
            color=color,
            s=45,
            label="Individual training seeds" if index == 0 else None,
        )
        ax.errorbar(
            index,
            value["mean"],
            yerr=value["sd"],
            color="black",
            marker="_",
            markersize=22,
            capsize=7,
            label="Mean and sample SD" if index == 0 else None,
        )
    ax.axhline(
        old["random_throughput"],
        color="gray",
        linestyle="--",
        label=f"Random = {old['random_throughput']:.2f}",
    )
    ax.set_xticks(range(3), labels)
    ax.set_ylabel("Deliveries per 1,000 joint steps")
    ax.set_title("Historical 5 by 5 task: six training seeds per method")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "historical_small_map.png", dpi=180)
    plt.close(fig)

    result = result if result is not None else read(root / "FINAL_RESULTS.json")
    bridge = result["algorithm_bridge"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    for index, method in enumerate(["iql", "vdn", "vdn_curriculum", "qmix", "mappo"]):
        group = next(
            r for r in bridge["aggregate"] if r["method"] == method and r["mode"] == "greedy"
        )
        seeds = sorted(
            (r for r in bridge["per_seed"] if r["method"] == method and r["mode"] == "greedy"),
            key=lambda r: r["seed"],
        )
        axes[0].scatter(index + np.linspace(-0.12, 0.12, 6), [r["throughput"] for r in seeds], s=30)
        axes[0].errorbar(
            index, group["mean"], yerr=group["sd"], fmt="_", color="black", markersize=20, capsize=6
        )
    axes[0].set_xticks(range(5), ["IQL", "VDN", "Curriculum\nVDN", "QMIX", "MAPPO"])
    axes[0].set_title("Primary comparison: greedy final policies")
    for seed in range(10, 16):
        paired = [
            next(
                r["throughput"]
                for r in bridge["per_seed"]
                if r["method"] == "mappo" and r["mode"] == mode and r["seed"] == seed
            )
            for mode in ["greedy", "stochastic"]
        ]
        axes[1].plot([0, 1], paired, "o-", alpha=0.75, label=f"seed {seed}")
    axes[1].set_xticks([0, 1], ["Greedy", "Stochastic"])
    axes[1].set_title("MAPPO evaluation modes")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.axhline(bridge["random_throughput"], linestyle="--", color="gray")
        ax.set_ylabel("Deliveries / 1,000 joint steps")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "5 by 5 algorithm bridge: six training seeds, fresh matched test episodes\nRetained IQL/VDN/curriculum baselines; new QMIX and MAPPO training. Error bars = SD"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(folder / "algorithm_bridge.png", dpi=170)
    plt.close(fig)
    plan = read(root / "algorithm_bridge/plan.json")
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for method, color in zip(
        ["iql", "vdn", "vdn_curriculum", "qmix", "mappo"],
        ["#225ea8", "#d95f0e", "#238b45", "#7a3e9d", "#b23659"],
        strict=True,
    ):
        curves = []
        for job in plan["jobs"]:
            if job["method"] != method:
                continue
            with (Path(job["run"]) / "validation.csv").open(encoding="utf-8", newline="") as handle:
                values = list(csv.DictReader(handle))
            steps = [int(v["step"]) for v in values]
            assert steps == list(range(0, 100001, 10000))
            curves.append([float(v["deliveries_per_1000_steps"]) for v in values])
        assert len(curves) == 6
        data = np.array(curves)
        mean, sd = data.mean(0), data.std(0, ddof=1)
        ax.plot(
            steps,
            mean,
            label=method.replace("vdn_curriculum", "curriculum VDN").upper(),
            color=color,
        )
        ax.fill_between(steps, np.maximum(0, mean - sd), mean + sd, color=color, alpha=0.10)
    ax.axvline(30000, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Joint training interactions")
    ax.set_ylabel("Validation deliveries / 1,000 joint steps")
    ax.set_title(
        "5 by 5 validation curves: mean and SD across six training seeds\nFive fixed validation episodes per point; dashed line is VDN curriculum switch"
    )
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "algorithm_bridge_validation.png", dpi=180)
    plt.close(fig)
    primary = result["primary_aggregate"]
    secondary = result["secondary_aggregate"]
    scenarios = sorted({r["scenario"] for r in primary})
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), squeeze=False)
    for ax, scenario in zip(axes.flat, scenarios, strict=True):
        greedy = next(r for r in primary if r["scenario"] == scenario and r["condition"] == "mappo")
        stochastic = next(r for r in secondary if r["scenario"] == scenario)
        ax.errorbar(
            [0, 1],
            [greedy["mean"], stochastic["mean"]],
            yerr=[greedy["sd"], stochastic["sd"]],
            fmt="o",
            capsize=6,
            color="#225ea8",
        )
        ax.axhline(greedy["random_throughput"], linestyle="--", color="gray")
        ax.set_xticks([0, 1], ["Greedy", "Stochastic"])
        ax.set_title(
            scenario.replace("warehouse_", "")
            .replace("_agents", " / robots ")
            .replace("_view", " / radius "),
            fontsize=10,
        )
        ax.set_ylabel("Deliveries / 1,000 joint steps", fontsize=9)
        ax.set_ylim(
            bottom=0,
            top=max(
                0.1,
                1.2
                * max(
                    greedy["mean"] + greedy["sd"],
                    stochastic["mean"] + stochastic["sd"],
                    greedy["random_throughput"],
                ),
            ),
        )
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "MAPPO evaluation modes: final 100k-step policies, three training seeds\nError bars are sample SD; dashed line is matched random policy"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(folder / "mappo_evaluation_modes.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_results(Path(__file__).resolve().parents[1] / "runs/final_results_20261123")
