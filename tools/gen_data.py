# SPDX-License-Identifier: Apache-2.0
"""Preprocess nuScenes into the MotionNet BEV format.

python tools/gen_data.py --nuscenes /path/to/nuscenes --split train --savepath $DATA/train
Requires the nuScenes devkit from the MotionNet repository on PYTHONPATH (see README).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from priormotion.data.generate import generate_scenes, load_nuscenes  # noqa: E402

SPLIT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "split.npy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nuscenes", required=True, help="root of the raw nuScenes v1.0-trainval data")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--savepath", required=True)
    parser.add_argument("--split-file", default=SPLIT_FILE, help="MotionNet scene split (data/split.npy)")
    args = parser.parse_args()

    scenes = np.load(args.split_file, allow_pickle=True).item()[args.split]
    scene_ids = sorted(int(s.split("_")[1]) for s in scenes)
    nusc = load_nuscenes(args.nuscenes)
    n = generate_scenes(nusc, scene_ids, args.split, args.savepath, log_every=20)
    print(f"done: {n} sequence groups written to {args.savepath}")


if __name__ == "__main__":
    main()
