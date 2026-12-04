from scripts.run_improvement_study import choose_variant


def test_screening_uses_mean_across_training_seeds_not_best_seed():
    scores = {
        "baseline": [3, 3, 3],
        "lower_lr": [7, 0, 0],
        "longer_horizon": [4, 3, 3],
    }
    assert choose_variant(scores) == "longer_horizon"


def test_exact_screening_ties_prefer_baseline_then_lower_lr():
    assert (
        choose_variant({name: [2, 2, 2] for name in ["lower_lr", "longer_horizon", "baseline"]})
        == "baseline"
    )
    assert (
        choose_variant({"baseline": [0, 0, 0], "lower_lr": [2, 2, 2], "longer_horizon": [2, 2, 2]})
        == "lower_lr"
    )
