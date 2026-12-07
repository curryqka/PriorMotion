# PriorMotion

Official code for **PriorMotion: Generative Class-Agnostic Motion Prediction with Raster-Vector Motion Field Priors** (ICCV 2025).

Kangan Qian, Jinyu Miao, Xinyu Jiao, Ziang Luo, Zheng Fu, Yining Shi, Yunlong Wang, Kun Jiang, Diange Yang

[[Paper (CVF)]](https://openaccess.thecvf.com/content/ICCV2025/html/Qian_PriorMotion_Generative_Class-Agnostic_Motion_Prediction_with_Raster-Vector_Motion_Field_Priors_ICCV_2025_paper.html)
[[arXiv]](https://arxiv.org/abs/2412.04020)
[[Weights (ModelScope)]](https://modelscope.cn/models/curryqka/PriorMotion)

PriorMotion predicts per-cell motion on LiDAR bird's-eye-view grids. It models motion field priors
(rigidity, temporal consistency, future interactions) as distributions in a structured latent space:
a raster-vector prior encoder (RVpE) captures the priors during training, and a generator with an
observation prior and a future posterior (DSpG) predicts the future motion field with a spatial GRU.

## Results

nuScenes test split, MotionNet protocol, EPE (m) at 1.0 s, batch size 1.

| Model | Static | Slow | Fast | OA (%) | MCA (%) |
|---|---|---|---|---|---|
| PriorMotion (paper, Table 2) | 0.0251 | 0.2247 | 0.8324 | 93.6 | 76.3 |
| PriorMotion (released checkpoint) | 0.0374 | 0.2316 | 0.8012 | 91.9 | 76.9 |

The latent is sampled from the observation prior at inference, so results can move in the third decimal with the sampling seed.

## Installation

```bash
conda create -n priormotion python=3.10 -y && conda activate priormotion
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the wheel for your CUDA
pip install -e .
```

Data preparation also needs the nuScenes devkit bundled with MotionNet:

```bash
git clone https://github.com/merlresearch/MotionNet.git third_party/MotionNet
export PYTHONPATH=$PWD/third_party/MotionNet/nuscenes-devkit/python-sdk:$PYTHONPATH
```

## Data

Download nuScenes v1.0-trainval, then build the BEV data with the MotionNet split (`data/split.npy`):

```bash
export PRIORMOTION_DATA=/path/to/priormotion_data
for s in train val test; do
  python tools/gen_data.py --nuscenes /path/to/nuscenes --split $s --savepath $PRIORMOTION_DATA/$s
done
# evaluation reads a flat directory
python tools/flatten_eval_data.py $PRIORMOTION_DATA/val
python tools/flatten_eval_data.py $PRIORMOTION_DATA/test
```

## Evaluation

Download `priormotion_nuscenes.pth` from [ModelScope](https://modelscope.cn/models/curryqka/PriorMotion) into `checkpoints/`, then:

```bash
modelscope download --model curryqka/PriorMotion priormotion_nuscenes.pth --local_dir checkpoints
python tools/eval.py --ckpt checkpoints/priormotion_nuscenes.pth \
    --data-root $PRIORMOTION_DATA/test --split test --out-dir results/test
```

`results/test/metrics.json` holds the per-frame mean and median EPE for each speed tier and the classification accuracy.

## Training

```bash
python tools/train.py --config configs/priormotion.yaml --run-dir work_dirs/priormotion_s0
```

The default setting uses batch size 2 with 2-step gradient accumulation (effective batch size 4) and 45 epochs; one run fits on a 48 GB GPU.

## Citation

```bibtex
@InProceedings{Qian_2025_ICCV,
    author    = {Qian, Kangan and Miao, Jinyu and Jiao, Xinyu and Luo, Ziang and Fu, Zheng and Shi, Yining and Wang, Yunlong and Jiang, Kun and Yang, Diange},
    title     = {PriorMotion: Generative Class-Agnostic Motion Prediction with Raster-Vector Motion Field Priors},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {27284-27294}
}
```

## Acknowledgements and license

The BEV pre-processing, data loading, MotionNet backbone and heads, losses and evaluation are derived from
[MotionNet](https://github.com/merlresearch/MotionNet) (Copyright (C) 2020, 2023 MERL) and are released under
AGPL-3.0-or-later. The PriorMotion-specific code is released under Apache-2.0. Each file states its license in its
SPDX header; see [LICENSE](LICENSE). The released weights were trained on nuScenes and are subject to the
[nuScenes terms of use](https://www.nuscenes.org/terms-of-use) (non-commercial).
