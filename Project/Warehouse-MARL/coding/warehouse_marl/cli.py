import argparse
import hashlib
import json
from pathlib import Path

from .config import CONDITIONS, ExperimentConfig, config_from_dict


def parser():
    p = argparse.ArgumentParser(description="Warehouse MARL: IQL, VDN, and curriculum experiments")
    sub = p.add_subparsers(dest="command", required=True)

    def config_args(command):
        command.add_argument("--config", type=Path)
        command.add_argument("--steps", type=int, help="Override total joint environment steps")
        command.add_argument("--device", choices=["auto", "cpu", "cuda"])

    for name in ("train", "suite", "smoke", "doctor"):
        c = sub.add_parser(name)
        config_args(c)
        c.add_argument("--output", type=Path, required=True)
        if name == "train":
            c.add_argument("--condition", choices=(*CONDITIONS, "qmix", "mappo"))
            c.add_argument("--seed", type=int)
            c.add_argument("--resume", type=Path)
        elif name in ("suite", "smoke"):
            c.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
            c.add_argument("--test-episodes", type=int, default=None)
            c.add_argument("--skip-completed", action="store_true")
    c = sub.add_parser("evaluate")
    c.add_argument("--checkpoint", type=Path)
    c.add_argument("--random", action="store_true")
    c.add_argument("--config", type=Path)
    c.add_argument("--episodes", type=int, default=50)
    c.add_argument("--split", choices=["validation", "test", "demo"], default="test")
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--gif", action="store_true", help="Record the first evaluation episode")
    c.add_argument("--frame-stride", type=int, default=2)
    c.add_argument("--policy-mode", choices=["greedy", "stochastic"], default="greedy")
    c.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Shift evaluation seeds within this split without crossing namespaces",
    )
    c = sub.add_parser("select-checkpoint")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("plot")
    c.add_argument("--root", type=Path, required=True)
    c.add_argument("--output", type=Path)
    c.add_argument("--additional-root", type=Path, action="append", default=[])
    for name in ("demo", "diagnose"):
        c = sub.add_parser(name)
        c.add_argument("--checkpoint", type=Path)
        c.add_argument("--random", action="store_true")
        c.add_argument("--config", type=Path)
        c.add_argument("--output", type=Path, required=True)
        if name == "demo":
            c.add_argument("--frame-stride", type=int, default=2)
        else:
            c.add_argument("--episodes", type=int, default=3)
            c.add_argument("--split", choices=["validation", "demo"], default="validation")
            c.add_argument("--epsilon", type=float, default=0.0)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "select-checkpoint":
        from .selection import select_checkpoint

        print(json.dumps(select_checkpoint(args.run, args.output), indent=2))
        return
    if args.command == "plot":
        from .analysis import analyze

        print(json.dumps(analyze(args.root, args.output, args.additional_root), indent=2))
        return
    if args.command in ("evaluate", "demo", "diagnose"):
        import torch

        from .evaluation import actor_from_checkpoint, evaluate, save_evaluation

        torch.set_num_threads(1)
        if bool(args.checkpoint) == bool(args.random):
            raise ValueError("Choose exactly one of --checkpoint or --random")
        if args.checkpoint and args.config:
            raise ValueError("Checkpoint already contains its exact environment configuration")
        if (args.output / "summary.json").exists():
            raise FileExistsError(f"Output already contains an evaluation: {args.output}")
        if args.checkpoint:
            config, actor, state = actor_from_checkpoint(args.checkpoint)
        else:
            config = (
                config_from_dict(json.loads(args.config.read_text(encoding="utf-8")))
                if args.config
                else ExperimentConfig().validate()
            )
            actor = None
        if args.command == "diagnose":
            from .diagnostics import diagnose

            result = diagnose(config, actor, args.output, args.episodes, args.split, args.epsilon)
            print(json.dumps(result, indent=2))
            return
        split = "demo" if args.command == "demo" else args.split
        episodes = 1 if args.command == "demo" else args.episodes
        gif = args.output / "episode.gif" if args.command == "demo" or args.gif else None
        summary, records = evaluate(
            config,
            actor,
            episodes,
            split,
            gif,
            args.frame_stride,
            seed_offset=getattr(args, "seed_offset", 0),
            policy_mode=getattr(args, "policy_mode", "greedy"),
        )
        if args.checkpoint:
            summary.update(
                checkpoint=str(args.checkpoint),
                training_seed=config.seed,
                training_steps=state["step"],
                checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            )
        save_evaluation(args.output, summary, records)
        print(json.dumps(summary, indent=2))
        return
    if args.command == "train" and args.resume:
        from .utils import load_checkpoint

        if args.config or args.steps or args.condition or args.seed is not None or args.device:
            raise ValueError("Resume uses its saved configuration; do not pass overrides")
        config = config_from_dict(load_checkpoint(args.resume)["config"])
    else:
        config = (
            config_from_dict(json.loads(args.config.read_text(encoding="utf-8")))
            if args.config
            else ExperimentConfig()
        )
        if args.command == "smoke" and not args.config:
            config.total_steps = 600
            config.environment.episode_limit = 50
            config.hidden_dim = 32
            config.batch_size = 2
            config.warmup_episodes = 2
            config.updates_per_episode = 1
            config.epsilon_anneal_steps = 400
            config.eval_interval = 300
            config.validation_episodes = 1
            config.checkpoint_interval = 200
            config.log_interval_episodes = 4
        if args.steps is not None:
            config.total_steps = args.steps
            config.curriculum_switch_step = None
        if args.device:
            config.device = args.device
        if args.command == "train":
            if args.condition:
                config.condition = args.condition
            if args.seed is not None:
                config.seed = args.seed
            if config.condition in ("qmix", "mappo"):
                config = config_from_dict(config.to_dict())
        config.validate()
    if args.command == "doctor":
        from .experiments import doctor

        print(json.dumps(doctor(config, args.output), indent=2))
    elif args.command == "train":
        from .training import train

        print(json.dumps(train(config, args.output, args.resume), indent=2))
    else:
        from .analysis import analyze
        from .experiments import run_suite

        episodes = args.test_episodes or (3 if args.command == "smoke" else 50)
        run_suite(config, args.output, args.seeds, episodes, args.skip_completed)
        print(json.dumps(analyze(args.output), indent=2))


if __name__ == "__main__":
    main()
