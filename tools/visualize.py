# SPDX-License-Identifier: Apache-2.0
"""Render ground truth vs. PriorMotion prediction for one nuScenes scene as a GIF.

python tools/visualize.py --ckpt checkpoints/priormotion_nuscenes.pth \
    --data-root $PRIORMOTION_DATA/test --scene 101 --out results/vis/scene_101.gif
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from priormotion.data.dataset import DatasetSingleSeq  # noqa: E402
from tools.eval import load_model  # noqa: E402

VOXEL = 0.25
BG = (0.07, 0.07, 0.09)
POINT = (0.42, 0.42, 0.46)
CAT_COLORS = {1: (0.30, 0.62, 1.00), 2: (1.00, 0.45, 0.35), 3: (0.55, 0.85, 0.35), 4: (1.00, 0.80, 0.25)}
CAT_NAMES = {1: "Vehicle", 2: "Pedestrian", 3: "Bicycle", 4: "Others"}


def scene_indices(dataset, scene):
    """Indices of the scene's samples, in temporal order."""
    picks = []
    for i, f in enumerate(dataset.seq_files):
        parts = os.path.splitext(os.path.basename(f))[0].split("_")
        if parts[0] == str(scene):
            picks.append((int(parts[1]), i))
    return [i for _, i in sorted(picks)]


def predict(model, voxels, device):
    """Accumulated 1.0 s displacement (2, H, W) and cell category (H, W), masked as in evaluation."""
    with torch.no_grad():
        out = model(torch.from_numpy(voxels)[None].to(device))
    disp = out[0].cpu().numpy()
    disp = disp.reshape(-1, 2, *disp.shape[-2:]).sum(0)  # per-step offsets -> 1.0 s displacement
    cls, motion = out[1].cpu().numpy()[0], out[2].cpu().numpy()[0]
    cat = np.argmax(cls, axis=0)
    keep = (np.argmax(motion, axis=0) != 0) & (cat != 0) & (np.linalg.norm(disp, axis=0) > 0.2)
    return disp * keep, cat


def draw(ax, occupancy, cat, disp, title):
    img = np.empty(occupancy.shape + (3,), dtype=np.float32)
    img[:] = BG
    img[occupancy > 0] = POINT
    for c, color in CAT_COLORS.items():
        img[(cat == c) & (occupancy > 0)] = color
    ax.imshow(img.transpose(1, 0, 2), origin="lower", interpolation="nearest")
    xs, ys = np.nonzero((np.linalg.norm(disp, axis=0) > 0.2) & (occupancy > 0))
    sel = (xs % 3 == 0) & (ys % 3 == 0)
    xs, ys = xs[sel], ys[sel]
    ax.quiver(xs, ys, disp[0, xs, ys] / VOXEL, disp[1, xs, ys] / VOXEL, angles="xy", scale_units="xy",
              scale=1, color="white", width=0.0025, headwidth=3.5, headlength=4, alpha=0.9)
    ax.set_title(title, color="white", fontsize=13, pad=6)
    ax.set_axis_off()


def render(sample, disp_pred, cat_pred):
    voxels, disp_gt, valid, non_empty, cat_map = sample[:5]
    occupancy = non_empty
    cat_gt = np.argmax(cat_map, axis=-1)  # index 0 is background, as in the prediction
    gt = disp_gt[-1].transpose(2, 0, 1) * valid[-1] * (cat_gt > 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), facecolor=BG)
    draw(axes[0], occupancy, cat_gt, gt, "Ground truth")
    draw(axes[1], occupancy, cat_pred, disp_pred, "PriorMotion")
    handles = [plt.Line2D([], [], marker="s", ls="", color=CAT_COLORS[c], label=CAT_NAMES[c]) for c in CAT_COLORS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, labelcolor="white", fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.07, wspace=0.03)
    fig.canvas.draw()
    frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-root", required=True, help="flattened val or test directory")
    parser.add_argument("--scene", required=True, help="scene id, the prefix of the flattened file names")
    parser.add_argument("--out", required=True, help="output .gif (a .png of the first frame is written next to it)")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    dataset = DatasetSingleSeq(dataset_root=args.data_root, split="test", voxel_size=(0.25, 0.25, 0.4),
                               area_extents=np.array([[-32.0, 32.0], [-32.0, 32.0], [-3.0, 2.0]]), num_category=5)
    idx = scene_indices(dataset, args.scene)
    if not idx:
        sys.exit(f"no samples for scene {args.scene} under {args.data_root}")

    frames = []
    for i in idx:
        sample = dataset[i]
        disp_pred, cat_pred = predict(model, sample[0], device)
        frames.append(render(sample, disp_pred, cat_pred))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frames[0].save(os.path.splitext(args.out)[0] + ".png")
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)
    print(f"{len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
