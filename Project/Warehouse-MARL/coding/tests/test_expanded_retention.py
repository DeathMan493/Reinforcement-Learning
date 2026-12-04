import pytest
import torch

from scripts.run_expanded_study import compact_completed
from warehouse_marl.utils import save_torch, write_json


def checkpoints(tmp_path, completed=True):
    config = {"total_steps": 100}
    write_json(tmp_path / "config.json", config)
    write_json(
        tmp_path / "manifest.json",
        {"status": "completed" if completed else "interrupted", "updates": 2},
    )
    common = dict(
        config=config,
        step=100,
        updates=2,
        online={"weight": torch.ones(2)},
        mixer={"weight": torch.ones(3)},
    )
    save_torch(tmp_path / "final.pt", common | {"resumable": False})
    save_torch(tmp_path / "last.pt", common | {"resumable": True, "replay": []})
    return common


def test_compaction_keeps_final_policy_and_interrupted_replay(tmp_path):
    checkpoints(tmp_path, completed=False)
    assert compact_completed(tmp_path) == 0 and (tmp_path / "last.pt").exists()
    write_json(tmp_path / "manifest.json", {"status": "completed", "updates": 2})
    before = (tmp_path / "final.pt").read_bytes()
    assert compact_completed(tmp_path) > 0
    assert not (tmp_path / "last.pt").exists()
    assert (tmp_path / "final.pt").read_bytes() == before
    assert (tmp_path / "replay_retention.json").exists()


def test_compaction_refuses_different_final_policy(tmp_path):
    common = checkpoints(tmp_path)
    common["online"] = {"weight": torch.zeros(2)}
    save_torch(tmp_path / "final.pt", common | {"resumable": False})
    with pytest.raises(ValueError, match="policies differ"):
        compact_completed(tmp_path)
    assert (tmp_path / "last.pt").exists()
