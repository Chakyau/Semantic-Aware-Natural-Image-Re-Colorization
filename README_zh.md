# 语义感知自然图像重上色（MVP）

本项目提供一个可端到端跑通的最小可交付版本（MVP）：
- 合成配对数据（全局调色 + 语义分区调色）
- 预训练语义分割（DeepLabV3-ResNet50）
- 基线重上色网络（UNet）
- 训练 / 推理 / 评估脚本
- 对照实验（无语义 vs 有语义）

## 环境
- OS: Windows
- 原始图像（Open Images V7 validation）路径必须为：
  `Z:\Polyu\y3s1\FYP\Semantic-Aware Natural Image Re-Colorization\raw_images\openimages_v7_validation`

## 安装

1) 创建虚拟环境（可选）
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) 安装依赖
```powershell
pip install -r requirements.txt
```

> 如果需要 GPU 版 PyTorch，请先从 https://pytorch.org 安装 torch/torchvision，再执行 `requirements.txt`。

## 目录结构
- `configs/default.yaml`: 默认路径与超参数
- `datasets/paired`: 合成配对数据输出
- `weights/`: 分割模型权重（可手动放置）
- `outputs/`: 日志、指标、可视化结果
- `checkpoints/`: 模型权重

## 1) 合成配对数据
```powershell
python data\synthesize_pairs.py --config configs\default.yaml --max-images 2000 --strategy mixed
```
说明：
- `--strategy` 支持 `global_hsv`、`semantic_regions` 或 `mixed`
- `--max-images` 控制采样的原图数量
- 分割只对输入图像跑一次，mask 保存到 `datasets/paired/masks/`
- 语义分区基于 VOC 21 类（person/animal/vehicle/indoor/background）

## 2) 训练（对照实验）

A) 无语义（仅 RGB）：
```powershell
python train.py --config configs\default.yaml --no-semantics --run-name rgb
```

B) 有语义（RGB + mask）：
```powershell
python train.py --config configs\default.yaml --use-semantics --run-name sem
```

权重输出：
- `checkpoints/rgb_best.pth`, `checkpoints/rgb_last.pth`
- `checkpoints/sem_best.pth`, `checkpoints/sem_last.pth`

训练日志与样例：
- `outputs/metrics/training_log_rgb.csv`
- `outputs/metrics/training_log_sem.csv`
- `outputs/qualitative/train_samples_rgb.jpg`
- `outputs/qualitative/train_samples_sem.jpg`

## 3) 推理

单模型：
```powershell
python infer.py --config configs\default.yaml --checkpoint checkpoints\sem_best.pth --use-semantics
```

对照拼图（input / mask / pred(rgb) / pred(sem) / target）：
```powershell
python infer.py --config configs\default.yaml --ablation --checkpoint-no-sem checkpoints\rgb_best.pth --checkpoint-sem checkpoints\sem_best.pth
```

输出路径：
- `outputs/qualitative/`

## 4) 评估

单模型：
```powershell
python eval.py --config configs\default.yaml --checkpoint checkpoints\sem_best.pth --use-semantics
```

对照实验：
```powershell
python eval.py --config configs\default.yaml --ablation --checkpoint-no-sem checkpoints\rgb_best.pth --checkpoint-sem checkpoints\sem_best.pth
```

结果保存：
- `outputs/metrics/results.csv`

## 分割模型权重说明
- 若可联网，torchvision 会自动下载预训练权重
- 离线情况下请手动放置：`weights/segmentation_deeplabv3_resnet50.pth`
- 详见 `weights/README.md`
