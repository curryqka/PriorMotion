# SPDX-License-Identifier: Apache-2.0
# Note: this module depends at runtime on AGPL-3.0-or-later code (losses, data, evaluation)
# derived from MERL MotionNet. See LICENSE.
"""PriorMotion trainer.

Training is teacher-forced: scene GT (class 5 ch + displacement 2T ch + motion state 2 ch) is
passed to the model so the future posterior is sampled instead of the observation prior. The
objective is aux_re_weight * MotionNet loss + kld_weight * KL(future || present).
"""
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim

from priormotion.config import fix_all_seeds
from priormotion.data.dataset import AREA_EXTENTS, VOXEL_SIZE, TrainDatasetMultiSeq
from priormotion.data.instances import get_instance_info
from priormotion.evaluate import evaluate
from priormotion.losses import _LOSS_KEYS, LossConfig, compute_losses, kl_future_present
from priormotion.models import PriorMotion

HEIGHT_FEAT = 13


def build_scene_gt(cat, disp_gt, motion_gt):
    """Scene GT with the adjacent-sequence dim flattened: cls 5 ch + disp 2T ch + motion 2 ch."""
    b, adj = cat.shape[0], cat.shape[1]
    cls_map = cat.permute(0, 1, 4, 2, 3).reshape(b * adj, 5, 256, 256)
    t = disp_gt.shape[2]
    disp_map = disp_gt.permute(0, 1, 4, 2, 3, 5).reshape(b * adj, 2 * t, 256, 256)
    motion_map = motion_gt.permute(0, 1, 4, 2, 3).reshape(b * adj, 2, 256, 256)
    return torch.cat([cls_map, disp_map, motion_map], dim=1)


def _latest_ckpt(ckpt_dir):
    found = [(int(f[6:-4]), f) for f in os.listdir(ckpt_dir)
             if f.startswith("epoch_") and f.endswith(".pth") and f[6:-4].isdigit()]
    if not found:
        return None
    return os.path.join(ckpt_dir, max(found)[1])


def train(cfg, run_dir):
    ckpt_dir = os.path.join(run_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    tcfg, mcfg, lcfg = cfg["train"], cfg["model"], cfg["loss"]
    fix_all_seeds(tcfg.get("seed", 0))

    trainset = TrainDatasetMultiSeq(
        dataset_root=cfg["data"]["train_root"], future_frame_skip=0,
        voxel_size=VOXEL_SIZE, area_extents=AREA_EXTENTS,
        num_past_frames=5, num_future_frames=20, num_category=5,
        cache_size=tcfg.get("cache_size", 2500))
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=tcfg["batch_size"], shuffle=True, num_workers=tcfg.get("workers", 4))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_rvpe = mcfg.get("use_rvpe", True)
    num_grid = mcfg.get("num_grid", 20)
    model = nn.DataParallel(PriorMotion(
        out_seq_len=20, motion_category_num=2, height_feat_size=HEIGHT_FEAT,
        use_rvpe=use_rvpe, num_grid=num_grid)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["optim"]["lr"])
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg["optim"]["milestones"], gamma=0.5)

    start_epoch = 1
    latest = _latest_ckpt(ckpt_dir)
    if latest is not None:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = state["epoch"] + 1
        print(f"resumed from {latest}")

    loss_cfg = LossConfig(**{k: v for k, v in lcfg.items() if k in _LOSS_KEYS})
    aux_re_weight = lcfg.get("aux_re_weight", 5.0)
    kld_weight = lcfg.get("kld_weight", 0.5)
    accum_steps = tcfg.get("accum_steps", 1)
    log_path = os.path.join(run_dir, "train.jsonl")

    def log(record):
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    for epoch in range(start_epoch, tcfg["epochs"] + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()  # MotionNet order: the schedule steps at the start of each epoch
        model.train()
        epoch_loss, n_steps, t0 = 0.0, 0, time.time()

        for i, data in enumerate(trainloader):
            padded, disp_gt, valid, non_empty, cat, trans, motion_gt, inst, npf, _ = data
            padded = padded.view(-1, npf[0].item(), 256, 256, HEIGHT_FEAT).to(device)
            scene_gt = build_scene_gt(cat, disp_gt, motion_gt).to(device)

            instance_info = None
            if use_rvpe:
                b_adj, t_frames = disp_gt.shape[0] * disp_gt.shape[1], disp_gt.shape[2]
                instance_info = get_instance_info(
                    disp_gt.permute(0, 1, 2, 5, 3, 4).reshape(b_adj, t_frames, 2, 256, 256).numpy(),
                    cat.permute(0, 1, 4, 2, 3).reshape(b_adj, 5, 256, 256).numpy(),
                    inst.reshape(b_adj, 256, 256).numpy(),
                    num_grid=num_grid)

            disp_pred, class_pred, motion_pred, vae = model(padded, scene_gt=scene_gt, instance_info=instance_info)
            if i % accum_steps == 0:
                optimizer.zero_grad()
            aux, parts = compute_losses(loss_cfg, disp_gt, valid, cat, disp_pred, non_empty, class_pred,
                                        motion_gt, motion_pred, trans, inst, device)
            if aux is None:
                continue
            kl = kl_future_present(vae["present_mu"], vae["present_log_sigma"],
                                   vae["future_mu"], vae["future_log_sigma"])
            total = (aux_re_weight * aux + kld_weight * kl) / accum_steps
            total.backward()
            if (i + 1) % accum_steps == 0 or i + 1 == len(trainloader):
                optimizer.step()

            epoch_loss += float(parts[0])
            n_steps += 1
            if i % cfg.get("log_interval", 50) == 0:
                log({"epoch": epoch, "step": i + 1, "loss": float(total) * accum_steps,
                     "disp": parts[0], "cls": parts[1], "motion": parts[2], "kl": float(kl), "lr": lr_now})

        record = {"epoch": epoch, "train_disp_loss": epoch_loss / max(n_steps, 1), "time": round(time.time() - t0, 1)}
        if cfg["data"].get("val_root") and (epoch % tcfg.get("val_interval", 5) == 0 or epoch == tcfg["epochs"]):
            res = evaluate(model, cfg["data"]["val_root"], split="val", batch_size=tcfg.get("val_batch_size", 2),
                           device=device)
            record["val"] = {"epe": {k: v["mean"] for k, v in res["epe"].items()},
                             "OA": res["cls"]["OA"], "MCA": res["cls"]["MCA"]}
        log(record)
        print(record)

        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict()},
                   os.path.join(ckpt_dir, f"epoch_{epoch}.pth"))
    return run_dir
