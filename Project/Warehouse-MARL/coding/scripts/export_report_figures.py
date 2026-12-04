"""Export actual seeded simulator states for report figures; no policy training."""

from pathlib import Path

from PIL import Image

from warehouse_marl.config import EnvironmentConfig, ExperimentConfig
from warehouse_marl.environment import WarehouseEnv
from warehouse_marl.rendering import render_frame


def main():
    coding_root = Path(__file__).resolve().parents[1]
    output = coding_root.parent / "documentation/reports/figures"
    output.mkdir(parents=True, exist_ok=True)
    small = ExperimentConfig.load(coding_root / "configs/study_small.json")
    for name, config, label in (
        ("original_tiny", EnvironmentConfig(), "Original tiny warehouse (10 x 11)"),
        ("small_task", small.environment, "Custom warehouse (5 x 5)"),
    ):
        env = WarehouseEnv(config)
        try:
            env.reset(0)
            image = Image.fromarray(render_frame(env, label, cell_size=60))
            image.save(output / f"{name}.png")
            print(output / f"{name}.png")
        finally:
            env.close()


if __name__ == "__main__":
    main()
