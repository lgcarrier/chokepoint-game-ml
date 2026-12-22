"""Run from the repository root with python3 -m ml.training."""
import argparse
import json
import math
import pickle

import torch

from .trainer import SOURCES, score, select_device, train


def main():
    parser = argparse.ArgumentParser(prog="python3 -m ml.training",
                                     description="Train or evaluate a Chokepoint 16 Hz policy from v1 datasets.")
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser("train", help="Train on the train split and select using validation")
    fit.set_defaults(run=train)
    fit.add_argument("--out", required=True, help="Fresh training run directory")
    fit.add_argument("--epochs", type=int, default=12)
    fit.add_argument("--patience", type=int, default=4, help="Stop after N validation misses, 0 disables")
    fit.add_argument("--lr", type=float, help="Defaults to 0.001, 0.0001 for human or 0.0003 for post-plant fine-tuning")
    fit.add_argument("--seed", type=int, default=713)
    fit.add_argument("--no-mirror", dest="mirror", action="store_false", help="Use original training rows only")
    fit.add_argument("--priority-dir", metavar="DIR",
                     help="Apply saved per-row priorities to mirrored training clips from DIR/selected")
    init = fit.add_mutually_exclusive_group()
    init.add_argument("--fine-tune", metavar="CHECKPOINT", help="Start from a saved policy and use human rows only")
    init.add_argument("--post-plant", metavar="CHECKPOINT",
                      help="Fine-tune on scripted decisions from post-plant datasets only")
    check = commands.add_parser("evaluate", help="Score a saved policy against a held-out split")
    check.set_defaults(run=score)
    check.add_argument("--checkpoint", required=True)
    check.add_argument("--split", choices=["validation", "test"], default="validation")
    check.add_argument("--out", help="Optional new JSON report file")
    for command in (fit, check):
        command.add_argument("prefixes", nargs="+", help="Dataset prefixes without .bin or .meta.json")
        command.add_argument("--source", choices=list(SOURCES), help="bots includes native and model seats")
        command.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
        command.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("Batch size must be positive")
    if args.run == train:
        if args.epochs <= 0 or args.patience < 0 or not 0 <= args.seed <= 0xffffffff:
            parser.error("Use positive epochs, nonnegative patience and a 32-bit unsigned seed")
        if args.lr is not None and not (math.isfinite(args.lr) and args.lr > 0):
            parser.error("Learning rate must be positive and finite")
    try:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        result = args.run(args, select_device(args.device))
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
