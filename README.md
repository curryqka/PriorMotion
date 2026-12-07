# PriorMotion

Official code for **PriorMotion: Generative Class-Agnostic Motion Prediction with Raster-Vector Motion Field Priors** (ICCV 2025).

Kangan Qian, Jinyu Miao, Xinyu Jiao, Ziang Luo, Zheng Fu, Yining Shi, Yunlong Wang, Kun Jiang, Diange Yang

[[Paper (CVF)]](https://openaccess.thecvf.com/content/ICCV2025/html/Qian_PriorMotion_Generative_Class-Agnostic_Motion_Prediction_with_Raster-Vector_Motion_Field_Priors_ICCV_2025_paper.html)
[[arXiv]](https://arxiv.org/abs/2412.04020)
[[Weights (ModelScope)]](https://modelscope.cn/models/curryqka/PriorMotion)

## Results

nuScenes test split, MotionNet protocol, EPE (m) at 1.0 s, batch size 1.

| Model | Static | Slow | Fast | OA (%) | MCA (%) |
|---|---|---|---|---|---|
| PriorMotion (released checkpoint) | 0.0374 | 0.2316 | 0.8012 | 91.9 | 76.9 |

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

## Training

```bash
python tools/train.py --config configs/priormotion.yaml --run-dir work_dirs/priormotion_s0
```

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
