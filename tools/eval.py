# SPDX-License-Identifier: Apache-2.0
"""Evaluate a PriorMotion checkpoint (motionnet_v1 protocol: static / slow / fast EPE, OA, MCA).

python tools/eval.py --ckpt checkpoints/priormotion_nuscenes.pth --data-root $DATA/test --out-dir results/test
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from priormotion.evaluate import evaluate  # noqa: E402
from priormotion.models import PriorMotion  # noqa: E402


def load_model(ckpt_path, device):
    """Load released weights (inference-only state dict) or a training checkpoint."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    has_rvpe = any(k.startswith("rpe.") for k in state)
    model = PriorMotion(out_seq_len=20, motion_category_num=2, use_rvpe=has_rvpe)
    model.load_state_dict(state)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-root", required=True, help="flattened val or test directory")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0, help="seed for sampling the latent from the observation prior")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    metrics = evaluate(model, args.data_root, split=args.split, out_dir=args.out_dir,
                       batch_size=args.bs, num_workers=args.workers, device=device, ckpt_path=args.ckpt)
    print(f"OA {metrics['cls']['OA']:.4f}  MCA {metrics['cls']['MCA']:.4f}")
    for tier, v in metrics["epe"].items():
        print(f"EPE {tier:6s} @1.0s mean {v['per_frame_mean'][-1]:.4f}  median {v['per_frame_median'][-1]:.4f}")


if __name__ == "__main__":
    main()
