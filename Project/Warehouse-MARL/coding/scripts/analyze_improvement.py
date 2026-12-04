"""Audit the completed tuning experiment and show paired training-seed outcomes."""

import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
import torch

from warehouse_marl.utils import load_checkpoint, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/improvement_20261015"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    result = read(ROOT / "results.json")
    assert result["status"] == "completed"
    protocol = read(ROOT / "protocol.json")
    assert (
        hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest()
        == result["decision"]["protocol_sha256"]
    )
    records = []
    for manifest_path in [
        *(ROOT / "screen").glob("*/seed_*/manifest.json"),
        *(ROOT / "confirmation").glob("*/seed_*/manifest.json"),
    ]:
        run = manifest_path.parent
        cfg, manifest = read(run / "config.json"), read(manifest_path)
        checkpoint = load_checkpoint(run / "final.pt")
        assert (
            manifest["status"] == "completed" and checkpoint["step"] == cfg["total_steps"] == 100000
        )
        assert checkpoint["config"] == cfg and checkpoint["updates"] == manifest["updates"]
        assert all(torch.isfinite(value).all() for value in checkpoint["online"].values())
        assert manifest["provenance"]["source_sha256"] == protocol["source_sha256"]
        with (run / "training.csv").open(encoding="utf-8", newline="") as handle:
            training = list(csv.DictReader(handle))
        assert sum(int(row["length"]) for row in training) == 100000
        assert all(float(row["team_return"]) == int(row["deliveries"]) for row in training)
        assert len(read_csv(run / "curriculum.csv")) == 1
        assert int(read_csv(run / "curriculum.csv")[0]["step"]) == 30000
        records.append(str(run.relative_to(ROOT)))
    for directory in ["screen_selection", "confirmation_selection"]:
        for path in (ROOT / directory).glob("*/seed_*/selection.json"):
            selection = read(path)
            assert (
                selection["selection_split"] == "validation"
                and selection["tie_break"] == "earliest_step"
            )
            assert (
                hashlib.sha256((path.parent / "policy.pt").read_bytes()).hexdigest()
                == selection["checkpoint_sha256"]
            )
            candidates = selection["candidates"]
            assert (
                selection["selected_step"]
                == max(candidates, key=lambda row: (row["validation_score"], -row["step"]))["step"]
            )
    for path in (ROOT / "test").rglob("summary.json"):
        summary = read(path)
        episodes = read_csv(path.parent / "episodes.csv")
        assert (
            summary["seed_list"]
            == [int(row["seed"]) for row in episodes]
            == list(range(2_000_001_000, 2_000_001_050))
        )
        assert summary["total_deliveries"] == sum(int(row["deliveries"]) for row in episodes)
        assert summary["total_steps"] == sum(int(row["steps"]) for row in episodes) == 25000
        assert all(float(row["team_return"]) == int(row["deliveries"]) for row in episodes)
    groups = result["confirmation"]
    names = list(groups)
    differences = {}
    for name in names:
        selected, final = groups[name]["selected"]["scores"], groups[name]["final"]["scores"]
        differences[f"{name}_selection_minus_final"] = paired(selected, final)
    winner = result["decision"]["selected_variant"]
    if winner != "baseline":
        differences["primary_winner_minus_baseline"] = paired(
            groups[winner]["selected"]["scores"], groups["baseline"]["selected"]["scores"]
        )
    audit = dict(
        passed=True,
        audited_new_runs=len(records),
        runs=records,
        paired_differences=differences,
        statistical_unit="training seed (n=3), not test episode",
        limitation="No significance or general superiority claim from three seeds and one map",
    )
    write_json(ROOT / "audit.json", audit)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    colors = ["#225ea8", "#d95f0e", "#238b45"]
    for ax, kind in zip(axes, ["selected", "final"], strict=True):
        for index, name in enumerate(names):
            row = groups[name][kind]
            ax.errorbar(
                index,
                row["mean"],
                yerr=row["sd"],
                fmt="_",
                markersize=24,
                capsize=8,
                color="black",
                zorder=2,
            )
        for seed_index, seed in enumerate(protocol["confirmation_seeds"]):
            values = [groups[name][kind]["scores"][seed_index] for name in names]
            ax.plot(
                range(len(names)),
                values,
                "o-",
                alpha=0.8,
                color=colors[seed_index],
                label=f"training seed {seed}",
            )
        ax.axhline(
            result["random_throughput"], linestyle="--", color="gray", label="random baseline"
        )
        ax.set_xticks(range(len(names)), [name.replace("_", " ") for name in names])
        ax.set_title(
            "Validation-selected checkpoint" if kind == "selected" else "Final-budget checkpoint"
        )
        ax.grid(axis="y", alpha=0.2)
    upper = max(
        max(max(row["scores"]), row["mean"] + row["sd"])
        for policies in groups.values()
        for row in policies.values()
    )
    axes[0].set_ylim(0, max(upper, result["random_throughput"]) * 1.15)
    axes[0].set_ylabel("Test deliveries / 1,000 joint steps")
    axes[1].legend(fontsize=8)
    fig.suptitle("Independent confirmation: all three training seeds; black bars = mean ± SD")
    fig.tight_layout()
    fig.savefig(ROOT / "confirmation_comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    screening = result["decision"]["scores"]
    for index, (name, values) in enumerate(screening.items()):
        ax.errorbar(
            index,
            statistics.mean(values),
            yerr=statistics.stdev(values),
            fmt="_",
            color="black",
            markersize=24,
            capsize=8,
        )
        for seed_index, value in enumerate(values):
            ax.scatter(
                index + (seed_index - 1) * 0.07,
                value,
                color=colors[seed_index],
                label=f"training seed {protocol['screen_seeds'][seed_index]}"
                if index == 0
                else None,
            )
    ax.set_xticks(range(len(screening)), [name.replace("_", " ") for name in screening])
    ax.set_ylabel("Validation deliveries / 1,000 joint steps")
    ax.set_title("Screening validation only: all seeds; mean ± training-seed SD")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "screening_validation.png", dpi=160)
    plt.close(fig)
    lines = [
        "# Paired confirmation analysis",
        "",
        "Each difference pairs the same training seed and matching test episodes.",
        "",
        "| Comparison | Differences for seeds 40, 41, 42 | Mean difference ± SD | Positive seeds |",
        "|---|---|---:|---:|",
    ]
    for name, row in differences.items():
        lines.append(
            f"| {name} | {', '.join(f'{v:+.3f}' for v in row['differences'])} | {row['mean']:+.3f} ± {row['sd']:.3f} | {row['positive_seeds']}/3 |"
        )
    if winner == "baseline":
        interpretation = "Neither proposed parameter change won validation screening. No parameter improvement is claimed; confirmation measures baseline stability and checkpoint selection only."
    else:
        effect = differences["primary_winner_minus_baseline"]
        interpretation = (
            "The chosen parameter change has a positive observed mean on independent confirmation. This is limited evidence, not proof of a reproducible or statistically significant advantage."
            if effect["mean"] > 0
            else "The validation-selected parameter change did not improve the mean on independent confirmation. The proposed parameter improvement was not confirmed. Retain and report this negative result."
        )
    lines += [
        "",
        interpretation,
        "",
        "The primary comparison gives both settings the same checkpoint-selection opportunity. Selected-versus-final gains are a separate effect. No test scores were used to choose settings or checkpoints.",
        "",
        "All new run budgets, reward counts, finite checkpoint weights, curriculum boundaries, test seed lists, source hashes and selected-policy checksums pass audit. See audit.json and raw records.",
        "",
        "Historical test results were already known when this follow-up was designed. This is a prospectively specified follow-up with fresh confirmation tests, not a claim that the original study remained untouched. The candidate ranking uses only the new screening-validation measurements.",
    ]
    selection_effect = differences["baseline_selection_minus_final"]
    lines += [
        "",
        f"Baseline checkpoint selection changed mean throughput by {selection_effect['mean']:+.3f} deliveries per 1,000 steps and improved {selection_effect['positive_seeds']}/3 confirmation seeds. This comparison does not support adopting the five-episode checkpoint-selection rule as a dependable small-map improvement.",
    ]
    (ROOT / "PAIRED_ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def paired(first, second):
    values = [a - b for a, b in zip(first, second, strict=True)]
    return dict(
        differences=values,
        mean=statistics.mean(values),
        sd=statistics.stdev(values),
        positive_seeds=sum(value > 0 for value in values),
    )


if __name__ == "__main__":
    main()
