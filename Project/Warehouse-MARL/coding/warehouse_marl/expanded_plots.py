"""Scientific figures for the stratified expanded study; no cross-task pooling."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .scenarios import TRANSFER_LAYOUT, available_layouts


def plot_study(output, specification, aggregate):
    layouts, robots = specification["layouts"], specification["robot_counts"]
    views, methods = specification["sensor_ranges"], specification["conditions"]
    indexed = {(row["scenario"], row["condition"]): row for row in aggregate}
    for per_robot in [False, True]:
        fig, axes = plt.subplots(
            len(layouts), len(robots), figsize=(6 * len(robots), 3.7 * len(layouts)), squeeze=False
        )
        for i, layout in enumerate(layouts):
            for j, agents in enumerate(robots):
                ax = axes[i, j]
                for method in methods:
                    rows = [
                        indexed[(f"{layout}_agents{agents}_view{view}", method)] for view in views
                    ]
                    divisor = agents if per_robot else 1
                    ax.errorbar(
                        views,
                        [row["mean"] / divisor for row in rows],
                        yerr=[row["sd"] / divisor for row in rows],
                        marker="o",
                        capsize=4,
                        label=method,
                    )
                random = [
                    indexed[(f"{layout}_agents{agents}_view{view}", methods[0])][
                        "random_throughput"
                    ]
                    / (agents if per_robot else 1)
                    for view in views
                ]
                ax.plot(views, random, "--", color="gray", label="random")
                ax.set_title(f"{layout}; {agents} robots")
                ax.set_xticks(views)
                ax.set_xlabel("Sensor range (grid-cell radius)")
                ax.set_ylabel(
                    "Deliveries / 1,000 " + ("robot steps" if per_robot else "joint steps")
                )
                ax.set_ylim(bottom=0)
                ax.grid(axis="y", alpha=0.2)
                if i == 0 and j == 0:
                    ax.legend(fontsize=8)
        label = (
            "INTEGRATION SMOKE — not evidence of learned performance"
            if specification["study_kind"] == "integration_smoke"
            else "Fixed-budget final-policy evaluation; error bars = training-seed SD"
        )
        fig.suptitle(label)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(
            output / ("throughput_per_robot.png" if per_robot else "throughput_by_scenario.png"),
            dpi=160,
        )
        plt.close(fig)
    cmap = ListedColormap(["#f1f4f7", "#47627a", "#d89424"])
    from .warehouse_maps import WAREHOUSE_HELDOUT

    registry = available_layouts()
    mapped = [(name, registry[name]) for name in layouts]
    heldout = (
        WAREHOUSE_HELDOUT
        if any(name.startswith("warehouse_") for name in layouts)
        else TRANSFER_LAYOUT
    )
    fig, axes = plt.subplots(1, len(mapped) + 1, figsize=(4 * (len(mapped) + 1), 4), squeeze=False)
    for ax, (name, layout) in zip(axes[0], [*mapped, ("held-out transfer", heldout)], strict=True):
        data = np.array(
            [[{".": 0, "x": 1, "g": 2}[char] for char in row] for row in layout.splitlines()]
        )
        ax.imshow(data, cmap=cmap, vmin=0, vmax=2)
        ax.set_title(name)
        ax.set_xticks(np.arange(-0.5, data.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, data.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(which="minor", bottom=False, left=False)
    fig.suptitle("Declared warehouse maps: shelves (blue), delivery goals (orange), roads (light)")
    fig.tight_layout()
    fig.savefig(output / "warehouse_layouts.png", dpi=180)
    plt.close(fig)
