# SPDX-License-Identifier: AGPL-3.0-or-later
# Derived from MERL MotionNet (https://github.com/merlresearch/MotionNet).
"""Preprocess nuScenes into MotionNet-format data, ported from the upstream data/gen_data.py loop.

Structural differences only:
- The caller supplies the scene list, allowing subsets; upstream processes a full split.
- The caller supplies the output directory; this creates it with makedirs instead of requiring
  its parent to exist.
Sampling, frame skipping, instance reordering, and sparsification are unchanged.
"""
import os

import numpy as np
def _devkit():
    """Lazily import the nuScenes devkit; only data preparation needs it."""
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud

    return NuScenes, LidarPointCloud

from priormotion.data.convert import convert_to_dense_bev, convert_to_sparse_bev

CLASS_MAP = {
    "vehicle.car": 1,
    "vehicle.bus.rigid": 1,
    "vehicle.bus.bendy": 1,
    "human.pedestrian": 2,
    "vehicle.bicycle": 3,
}  # background: 0, other: 4

# Sampling parameters differ between train and val/test, matching the upstream gen_data.py branches.
SPLIT_PARAMS = {
    "train": {"num_keyframe_skipped": 0, "nsweeps_back": 30, "nsweeps_forward": 20, "skip_frame": 0, "num_adj_seqs": 2},
    "val": {"num_keyframe_skipped": 1, "nsweeps_back": 25, "nsweeps_forward": 20, "skip_frame": 0, "num_adj_seqs": 1},
    "test": {"num_keyframe_skipped": 1, "nsweeps_back": 25, "nsweeps_forward": 20, "skip_frame": 0, "num_adj_seqs": 1},
}


def load_nuscenes(dataroot, version="v1.0-trainval"):
    NuScenes, _ = _devkit()
    return NuScenes(version=version, dataroot=dataroot, verbose=False)


def generate_scenes(nusc, scene_ids, split_kind, savepath, log_every=1):
    _, LidarPointCloud = _devkit()
    """Generate data for a list of scene indices (indices into nusc.scene).

    split_kind selects train/val/test sampling parameters. Writes <savepath>/<scene_idx>_<seq>/<adj>.npy.
    """
    params = SPLIT_PARAMS[split_kind]
    num_keyframe_skipped = params["num_keyframe_skipped"]
    nsweeps_back = params["nsweeps_back"]
    nsweeps_forward = params["nsweeps_forward"]
    skip_frame = params["skip_frame"]
    num_adj_seqs = params["num_adj_seqs"]

    os.makedirs(savepath, exist_ok=True)
    n_seq_saved = 0

    for scene_idx in scene_ids:
        curr_sample = nusc.get("sample", nusc.scene[scene_idx]["first_sample_token"])
        curr_sample_data = nusc.get("sample_data", curr_sample["data"]["LIDAR_TOP"])

        save_data_dict_list = list()
        save_box_dict_list = list()
        save_instance_token_list = list()
        adj_seq_cnt = 0
        save_seq_cnt = 0

        while curr_sample_data["next"] != "":
            all_pc, all_times, trans_matrices = LidarPointCloud.from_file_multisweep_bf_sample_data(
                nusc,
                curr_sample_data,
                return_trans_matrix=True,
                nsweeps_back=nsweeps_back,
                nsweeps_forward=nsweeps_forward,
            )
            pc = all_pc.points
            _, sort_idx = np.unique(all_times, return_index=True)
            unique_times = all_times[np.sort(sort_idx)]
            num_sweeps = len(unique_times)

            if num_sweeps != (nsweeps_back + nsweeps_forward):
                # Insufficient history/future sweeps; skip keyframes.
                flag = False
                for _ in range(num_keyframe_skipped + 1):
                    if curr_sample["next"] != "":
                        curr_sample = nusc.get("sample", curr_sample["next"])
                    else:
                        flag = True
                        break
                if flag:
                    break
                curr_sample_data = nusc.get("sample_data", curr_sample["data"]["LIDAR_TOP"])
                adj_seq_cnt = 0
                save_data_dict_list = list()
                save_box_dict_list = list()
                save_instance_token_list = list()
                continue

            save_data_dict = dict()
            box_data_dict = dict()
            curr_token_list = list()

            for tid in range(num_sweeps):
                _time = unique_times[tid]
                points_idx = np.where(all_times == _time)[0]
                _pc = pc[:, points_idx]
                save_data_dict["pc_" + str(tid)] = _pc

            save_data_dict["times"] = unique_times
            save_data_dict["num_sweeps"] = num_sweeps
            save_data_dict["trans_matrices"] = trans_matrices

            # Collect multi-sweep boxes for all instances at this keyframe.
            num_instances = 0
            corresponding_sample_token = curr_sample_data["sample_token"]
            corresponding_sample_rec = nusc.get("sample", corresponding_sample_token)

            for ann_token in corresponding_sample_rec["anns"]:
                ann_rec = nusc.get("sample_annotation", ann_token)
                category_name = ann_rec["category_name"]
                instance_token = ann_rec["instance_token"]

                flag = False
                for c, v in CLASS_MAP.items():
                    if category_name.startswith(c):
                        box_data_dict["category_" + instance_token] = v
                        flag = True
                        break
                if not flag:
                    box_data_dict["category_" + instance_token] = 4

                instance_boxes, instance_all_times, _, _ = LidarPointCloud.get_instance_boxes_multisweep_sample_data(
                    nusc, curr_sample_data, instance_token, nsweeps_back=nsweeps_back, nsweeps_forward=nsweeps_forward
                )
                assert np.array_equal(unique_times, instance_all_times), "The sweep and instance times are inconsistent!"
                assert num_sweeps == len(instance_boxes), "The number of instance boxes does not match that of sweeps!"

                box_data = np.zeros((len(instance_boxes), 3 + 3 + 4), dtype=np.float32)
                box_data.fill(np.nan)
                for r, box in enumerate(instance_boxes):
                    if box is not None:
                        row = np.concatenate([box.center, box.wlh, box.orientation.elements])
                        box_data[r] = row[:]

                box_data_dict["instance_boxes_" + instance_token] = box_data
                num_instances += 1
                curr_token_list.append(instance_token)

            save_data_dict["num_instances"] = num_instances
            save_data_dict_list.append(save_data_dict)
            save_box_dict_list.append(box_data_dict)
            save_instance_token_list.append(curr_token_list)

            adj_seq_cnt += 1
            if adj_seq_cnt == num_adj_seqs:
                # Reorder instance ids: common instances first, exclusive instances last.
                # Tokens are iterated in sorted order; upstream iterates a set, which is
                # hash-seed dependent and makes output non-deterministic.
                num_instance_token_list = len(save_instance_token_list)
                if num_instance_token_list > 1:
                    common_tokens = set(save_instance_token_list[0]).intersection(save_instance_token_list[1])
                    for l in range(2, num_instance_token_list):
                        common_tokens = common_tokens.intersection(save_instance_token_list[l])

                    for l in range(num_instance_token_list):
                        exclusive_tokens = set(save_instance_token_list[l]).difference(common_tokens)

                        curr_save_data_dict = save_data_dict_list[l]
                        curr_save_box_dict = save_box_dict_list[l]
                        counter = 0
                        for token in sorted(common_tokens):
                            curr_save_data_dict["instance_boxes_" + str(counter)] = curr_save_box_dict[
                                "instance_boxes_" + token
                            ]
                            curr_save_data_dict["category_" + str(counter)] = curr_save_box_dict["category_" + token]
                            counter += 1
                        for token in sorted(exclusive_tokens):
                            curr_save_data_dict["instance_boxes_" + str(counter)] = curr_save_box_dict[
                                "instance_boxes_" + token
                            ]
                            curr_save_data_dict["category_" + str(counter)] = curr_save_box_dict["category_" + token]
                            counter += 1
                        assert counter == curr_save_data_dict["num_instances"], "The number of instances is inconsistent."
                        save_data_dict_list[l] = curr_save_data_dict
                else:
                    curr_save_box_dict = save_box_dict_list[0]
                    curr_save_data_dict = save_data_dict_list[0]
                    for index, token in enumerate(save_instance_token_list[0]):
                        curr_save_data_dict["instance_boxes_" + str(index)] = curr_save_box_dict[
                            "instance_boxes_" + token
                        ]
                        curr_save_data_dict["category_" + str(index)] = curr_save_box_dict["category_" + token]
                    save_data_dict_list[0] = curr_save_data_dict

                for seq_idx, seq_data_dict in enumerate(save_data_dict_list):
                    dense_bev_data = convert_to_dense_bev(seq_data_dict)
                    sparse_bev_data = convert_to_sparse_bev(dense_bev_data)

                    seq_dir = os.path.join(savepath, str(scene_idx) + "_" + str(save_seq_cnt))
                    os.makedirs(seq_dir, exist_ok=True)
                    np.save(os.path.join(seq_dir, str(seq_idx) + ".npy"), arr=sparse_bev_data)

                n_seq_saved += 1
                if n_seq_saved % log_every == 0:
                    print(f"scene {scene_idx}: saved {save_seq_cnt + 1} seqs")

                save_seq_cnt += 1
                adj_seq_cnt = 0
                save_data_dict_list = list()
                save_box_dict_list = list()
                save_instance_token_list = list()

                # After saving an adjacent group, advance the keyframe by num_keyframe_skipped + 1.
                flag = False
                for _ in range(num_keyframe_skipped + 1):
                    if curr_sample["next"] != "":
                        curr_sample = nusc.get("sample", curr_sample["next"])
                    else:
                        flag = True
                        break
                if flag:
                    break
                curr_sample_data = nusc.get("sample_data", curr_sample["data"]["LIDAR_TOP"])
            else:
                # Adjacent sequences within a group are offset by skip_frame + 1 sample_data entries.
                flag = False
                for _ in range(skip_frame + 1):
                    if curr_sample_data["next"] != "":
                        curr_sample_data = nusc.get("sample_data", curr_sample_data["next"])
                    else:
                        flag = True
                        break
                if flag:
                    break

    return n_seq_saved
