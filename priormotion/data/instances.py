# SPDX-License-Identifier: Apache-2.0
"""Instance sequences for VpE, built from scene GT (training only)."""
import numpy as np


def get_instance_info(disp_gt, cat_gt, inst_map, num_grid=20, voxel_xy=0.25):
    """Paper-format instance sequences: num_grid points sampled along each instance trajectory plus per-frame displacements.

    disp_gt: (B, T, 2, H, W) in meters; cat_gt: (B, C, H, W); inst_map: (B, H, W).
    Returns per sample traj (N_ins, num_grid, 2) in pixel coords, disp_seq (N_ins, T, 2) in meters,
    onehot (N_ins, C). Trajectory = instance centroid + cumulative mean per-frame displacement
    (meters -> pixels, /0.25).
    """
    B, T, _, H, W = disp_gt.shape
    out_traj, out_disp, out_cat = [], [], []
    for b in range(B):
        traj_list, disp_list, cat_list = [], [], []
        ids = np.unique(inst_map[b])
        ids = ids[ids != 0]
        for iid in ids:
            cells = np.argwhere(inst_map[b] == iid)          # (M,2)
            # Advanced indexing yields (M, T, 2); mean over cells -> (T, 2) meters.
            seq = disp_gt[b, :, :, cells[:, 0], cells[:, 1]].mean(axis=0)
            centroid = cells.mean(axis=0)                    # pixels (row, col)
            path = centroid[None, :] + np.cumsum(seq, axis=0) / voxel_xy     # (T,2)
            # Resample num_grid points at equal arc length along the polyline.
            seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            target = np.linspace(0, s[-1], num_grid)
            pts = np.stack([np.interp(target, s, path[:, d]) for d in range(2)], axis=-1)
            traj_list.append(pts.astype(np.float32))
            disp_list.append(seq.astype(np.float32))
            cat_list.append((cat_gt[b, :, cells[0, 0], cells[0, 1]] == np.arange(cat_gt.shape[1])).astype(np.float32))
        out_traj.append(np.stack(traj_list) if traj_list else np.zeros([0, num_grid, 2], np.float32))
        out_disp.append(np.stack(disp_list) if disp_list else np.zeros([0, T, 2], np.float32))
        out_cat.append(np.stack(cat_list) if cat_list else np.zeros([0, cat_gt.shape[1]], np.float32))
    return out_traj, out_disp, out_cat
