# PriorMotion

[English](README.md) | **简体中文**

**PriorMotion: Generative Class-Agnostic Motion Prediction with Raster-Vector Motion Field Priors**（ICCV 2025）官方代码。

PriorMotion 在激光雷达鸟瞰图（BEV）栅格上进行类别无关的运动预测，采用由运动场先验引导的生成式模型。

[[论文]](https://openaccess.thecvf.com/content/ICCV2025/html/Qian_PriorMotion_Generative_Class-Agnostic_Motion_Prediction_with_Raster-Vector_Motion_Field_Priors_ICCV_2025_paper.html)
[[arXiv]](https://arxiv.org/abs/2412.04020)
[[权重]](https://modelscope.cn/models/curryqka/PriorMotion)
[[项目主页]](https://curryqka.github.io/PriorMotion/)

<p align="center"><img src="https://curryqka.github.io/PriorMotion/static/vis/scene_315.gif" width="90%" alt="真值与 PriorMotion 预测"></p>
<p align="center"><sub>nuScenes 测试场景，左：真值，右：PriorMotion（公开权重）；箭头为 1.0 秒位移。</sub></p>

<p align="center"><img src="https://curryqka.github.io/PriorMotion/static/img/overview.jpg" width="95%" alt="PriorMotion 结构"></p>

## 安装

```bash
conda create -n priormotion python=3.10 -y && conda activate priormotion
pip install torch --index-url https://download.pytorch.org/whl/cu121   # 按本机 CUDA 版本选择
pip install -e .
git clone https://github.com/merlresearch/MotionNet.git third_party/MotionNet
export PYTHONPATH=$PWD/third_party/MotionNet/nuscenes-devkit/python-sdk:$PYTHONPATH
```

## 数据

```bash
export PRIORMOTION_DATA=/path/to/priormotion_data
for s in train val test; do
  python tools/gen_data.py --nuscenes /path/to/nuscenes --split $s --savepath $PRIORMOTION_DATA/$s
done
python tools/flatten_eval_data.py $PRIORMOTION_DATA/val
python tools/flatten_eval_data.py $PRIORMOTION_DATA/test
```

## 评测

```bash
modelscope download --model curryqka/PriorMotion priormotion_nuscenes.pth --local_dir checkpoints
python tools/eval.py --ckpt checkpoints/priormotion_nuscenes.pth \
    --data-root $PRIORMOTION_DATA/test --split test --out-dir results/test
```

## 可视化

```bash
python tools/visualize.py --ckpt checkpoints/priormotion_nuscenes.pth \
    --data-root $PRIORMOTION_DATA/test --scene 315 --out results/vis/scene_315.gif
```

## 训练

```bash
python tools/train.py --config configs/priormotion.yaml --run-dir work_dirs/priormotion
```

## 引用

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

## 许可

源自 [MotionNet](https://github.com/merlresearch/MotionNet) 的部分采用 AGPL-3.0-or-later，其余部分采用 Apache-2.0（以各文件的 SPDX 头和 [LICENSE](LICENSE) 为准）。权重仅限非商业用途，并须遵守 [nuScenes 使用条款](https://www.nuscenes.org/terms-of-use)。
