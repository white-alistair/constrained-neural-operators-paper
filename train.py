"""
Train a model, see `constrained_neural_operators.training`.

    python train.py configs/<name>.yaml [--name NAME] [--rng-seed SEED] [--init-checkpoint PATH] [--resume]
    torchrun --nproc_per_node=4 train.py configs/<name>.yaml ...
"""

import argparse

from constrained_neural_operators.config import load_config
from constrained_neural_operators.training import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("config", help="YAML configuration file")
    parser.add_argument("--name", help="Name of the run, overrides the config file")
    parser.add_argument("--rng-seed", type=int, help="Random seed, overrides the config file")
    parser.add_argument(
        "--init-checkpoint", help="Checkpoint to take the initial weights from, overrides the config file"
    )
    parser.add_argument("--resume", action="store_true", help="Continue this run if it was interrupted")
    args = parser.parse_args()

    config = load_config(args.config, name=args.name, rng_seed=args.rng_seed, init_checkpoint=args.init_checkpoint)
    train(config, resume=args.resume)
