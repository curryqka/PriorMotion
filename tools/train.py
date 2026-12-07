# SPDX-License-Identifier: Apache-2.0
"""Train PriorMotion.

python tools/train.py --config configs/priormotion.yaml --run-dir work_dirs/priormotion_s0 [--set train.seed=1]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from priormotion.config import apply_overrides, load_config  # noqa: E402
from priormotion.train import train  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.seed=1")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    train(cfg, args.run_dir)


if __name__ == "__main__":
    main()
