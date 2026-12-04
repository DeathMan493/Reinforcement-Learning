"""Verify a clearly labelled successful replay against its historical test record."""

from pathlib import Path

import torch
from finalize_experiment_results import check_evaluation, read, rows, sha
from PIL import Image

from warehouse_marl import evaluation
from warehouse_marl.evaluation import actor_from_checkpoint
from warehouse_marl.rendering import render_frame
from warehouse_marl.utils import write_json

CODING = Path(__file__).resolve().parents[1]
ROOT = CODING / "runs/final_results_20261123"


def main():
    run = CODING / "runs/study_small_frozen_20261015/vdn_curriculum/seed_10"
    output = ROOT / "demos/historical_successful_example"
    original = rows(run / "test_evaluation/episodes.csv")
    expected = next(row for row in original if int(row["deliveries"]) > 0)
    reproduced = rows(output / "episodes.csv")
    assert reproduced == [expected], "Replay differs from the original recorded episode"
    result = check_evaluation(output, run / "final.pt")
    assert result["seed_list"] == [int(expected["seed"])]
    # Enlarge render cells so the small grid does not clip its textual legend.
    # This is the same episode and policy, with no changes to learning or scores.
    readable = output / "episode_readable.gif"
    if not readable.exists():
        config, actor, _ = actor_from_checkpoint(run / "final.pt")
        original_renderer = evaluation.render_frame
        try:
            evaluation.render_frame = lambda env, label: render_frame(env, label, cell_size=100)
            _, replay = evaluation.evaluate(
                config, actor, 1, "test", gif_path=readable, frame_stride=2, seed_offset=1
            )
        finally:
            evaluation.render_frame = original_renderer
        assert [{k: str(v) for k, v in row.items()} for row in replay] == [expected]
    with Image.open(readable) as animation:
        assert animation.n_frames >= 100
        for index, name in [(0, "first"), (animation.n_frames - 1, "last")]:
            animation.seek(index)
            animation.convert("RGB").save(output / f"frame_{name}.png")
        frame_count = animation.n_frames
    write_json(
        output / "SELECTION_DISCLOSURE.json",
        dict(
            visualization_only=True,
            selection_rule="First episode with nonzero deliveries in historical curriculum VDN seed10 test CSV",
            source_evaluation=str(run / "test_evaluation"),
            original_test_episodes=read(run / "test_evaluation/summary.json")["episodes"],
            selected_episode_seed=int(expected["seed"]),
            deliveries=result["total_deliveries"],
            exact_original_episode_reproduced=True,
            final_policy_sha256=sha(run / "final.pt"),
            gif_frames=frame_count,
            readable_gif="episode_readable.gif",
            disclosure="Selected successful historical episode for illustration. Not a representative average, new test result, or evidence of large-map success. Original aggregate scores remain unchanged.",
        ),
    )
    print(
        f"Verified illustrative replay: {result['total_deliveries']} deliveries, {frame_count} frames"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
