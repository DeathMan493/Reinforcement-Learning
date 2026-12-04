"""Illustrate a previously tested successful native-warehouse episode transparently."""

from pathlib import Path

import torch
from finalize_experiment_results import check_evaluation, read, rows, sha
from PIL import Image

from warehouse_marl.environment import WarehouseEnv
from warehouse_marl.evaluation import actor_from_checkpoint, evaluate, save_evaluation
from warehouse_marl.utils import write_json

CODING = Path(__file__).resolve().parents[1]
SOURCE = CODING / "runs/completion_20261015"
OUTPUT = CODING / "runs/final_results_20261123/demos/native_warehouse_successful_example"


def main():
    checkpoint = SOURCE / "original_selection/policy.pt"
    selection = read(SOURCE / "original_selection/selection.json")
    assert (
        selection["selection_split"] == "validation"
        and sha(checkpoint) == selection["checkpoint_sha256"]
    )
    expected = next(
        r for r in rows(SOURCE / "original_selected_test/episodes.csv") if int(r["deliveries"]) > 0
    )
    config, actor, state = actor_from_checkpoint(checkpoint)
    if not (OUTPUT / "summary.json").exists():
        result, replay = evaluate(
            config,
            actor,
            1,
            "test",
            gif_path=OUTPUT / "episode.gif",
            frame_stride=2,
            seed_offset=int(expected["seed"]) - 2000000000,
        )
        assert [{k: str(v) for k, v in r.items()} for r in replay] == [expected]
        result.update(checkpoint_sha256=sha(checkpoint), training_steps=state["step"])
        save_evaluation(OUTPUT, result, replay)
    result = check_evaluation(OUTPUT, checkpoint)
    assert rows(OUTPUT / "episodes.csv") == [expected]
    env = WarehouseEnv(config.environment)
    env.reset(int(expected["seed"]))
    try:
        height, width = env.raw.grid_size
        shelves = len(env.raw.shelfs)
    finally:
        env.close()
    with Image.open(OUTPUT / "episode.gif") as animation:
        animation.seek(animation.n_frames - 1)
        animation.convert("RGB").save(OUTPUT / "frame_last.png")
    write_json(
        OUTPUT / "SELECTION_DISCLOSURE.json",
        dict(
            visualization_only=True,
            rows=int(height),
            columns=int(width),
            shelves=shelves,
            algorithm=config.condition,
            checkpoint_step=state["step"],
            model_selection="Historical policy chosen using validation, with the recorded earliest-step tie break",
            episode_selection="First successful episode in its already recorded 50-episode held-out test",
            selected_episode_seed=int(expected["seed"]),
            deliveries=result["total_deliveries"],
            exact_original_episode_reproduced=True,
            source_checkpoint_sha256=sha(checkpoint),
            caveat="Selected successful illustration, not average performance or MAPPO success. The final 500k-step policy from this same training run collapsed to zero deliveries.",
        ),
    )
    print(
        f"Verified native warehouse replay: {height} by {width}, {result['total_deliveries']} deliveries"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
