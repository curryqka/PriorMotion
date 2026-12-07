# SPDX-License-Identifier: Apache-2.0
"""Flatten gen_data output from <scene>_<seq>/N.npy to <scene>_<seq>_<N>.npy.

The upstream DatasetSingleSeq used by eval.py only reads .npy files directly under a flat
directory; see the seq_files construction in
third_party/MotionNet/data/nuscenes_dataloader.py.
"""
import argparse
import os
import shutil

p = argparse.ArgumentParser()
p.add_argument("root", help="eval data root, e.g. $DATA/preprocessed/motionnet_v1/val")
args = p.parse_args()

moved = 0
for d in sorted(os.listdir(args.root)):
    subdir = os.path.join(args.root, d)
    if not os.path.isdir(subdir):
        continue
    for f in sorted(os.listdir(subdir)):
        assert f.endswith(".npy"), f"unexpected file {f} in {subdir}"
        src = os.path.join(subdir, f)
        dst = os.path.join(args.root, f"{d}_{f}")
        assert not os.path.exists(dst), f"target exists: {dst}"
        shutil.move(src, dst)
        moved += 1
    os.rmdir(subdir)
print(f"flattened {moved} files under {args.root}")
