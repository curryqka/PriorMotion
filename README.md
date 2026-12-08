# PriorMotion

**English** | [简体中文](README_zh-CN.md)

Official code for **PriorMotion: Generative Class-Agnostic Motion Prediction with Raster-Vector Motion Field Priors** (ICCV 2025).

PriorMotion predicts class-agnostic motion on LiDAR bird's-eye-view grids with a generative model guided by motion field priors.

[[Paper]](https://openaccess.thecvf.com/content/ICCV2025/html/Qian_PriorMotion_Generative_Class-Agnostic_Motion_Prediction_with_Raster-Vector_Motion_Field_Priors_ICCV_2025_paper.html)
[[arXiv]](https://arxiv.org/abs/2412.04020)
[[Weights]](https://modelscope.cn/models/curryqka/PriorMotion)
[[Project Page]](https://curryqka.github.io/PriorMotion/)

<p align="center"><img src="https://curryqka.github.io/PriorMotion/static/vis/scene_315.gif" width="90%" alt="Ground truth and PriorMotion prediction"></p>
<p align="center"><sub>nuScenes test scene. Left: ground truth; right: PriorMotion (released checkpoint). Arrows show 1.0 s displacement.</sub></p>

<p align="center"><img src="https://curryqka.github.io/PriorMotion/static/img/overview.jpg" width="95%" alt="PriorMotion architecture"></p>

## Installation

```bash
conda create -n priormotion python=3.10 -y && conda activate priormotion
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the wheel for your CUDA
pip install -e .
git clone https://github.com/merlresearch/MotionNet.git third_party/MotionNet
export PYTHONPATH=$PWD/third_party/MotionNet/nuscenes-devkit/python-sdk:$PYTHONPATH
```

## Data

```bash
export PRIORMOTION_DATA=/path/to/priormotion_data
for s in train val test; do
  python tools/gen_data.py --nuscenes /path/to/nuscenes --split $s --savepath $PRIORMOTION_DATA/$s
done
python tools/flatten_eval_data.py $PRIORMOTION_DATA/val
python tools/flatten_eval_data.py $PRIORMOTION_DATA/test
```

## Evaluation

```bash
modelscope download --model curryqka/PriorMotion priormotion_nuscenes.pth --local_dir checkpoints
python tools/eval.py --ckpt checkpoints/priormotion_nuscenes.pth \
    --data-root $PRIORMOTION_DATA/test --split test --out-dir results/test
```

## Visualization

```bash
python tools/visualize.py --ckpt checkpoints/priormotion_nuscenes.pth \
    --data-root $PRIORMOTION_DATA/test --scene 315 --out results/vis/scene_315.gif
```

## Training

```bash
python tools/train.py --config configs/priormotion.yaml --run-dir work_dirs/priormotion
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

## License

Parts derived from [MotionNet](https://github.com/merlresearch/MotionNet) are AGPL-3.0-or-later; the rest is Apache-2.0 (see the SPDX header of each file and [LICENSE](LICENSE)). The weights are for non-commercial use under the [nuScenes terms of use](https://www.nuscenes.org/terms-of-use).
