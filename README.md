# Semantic-Aware Natural Image Re-Colorization (MVP)

This repository provides an end-to-end MVP pipeline for semantic-aware recolorization:
- Synthetic paired dataset creation (global and semantic-region recolor)
- Pretrained semantic segmentation (DeepLabV3-ResNet50)
- Baseline recolor model (UNet)
- Train / infer / eval scripts
- Ablation: no semantics vs semantics

## Environment
- OS: Windows
- Raw images (Open Images V7 validation) must already exist at:
  `Z:\Polyu\y3s1\FYP\Semantic-Aware Natural Image Re-Colorization\raw_images\openimages_v7_validation`

## Setup

1) Create a virtual environment (optional):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies:
```powershell
pip install -r requirements.txt
```

> If you need GPU builds of PyTorch, install torch/torchvision from https://pytorch.org first, then install the rest from `requirements.txt`.

## Folder structure
- `configs/default.yaml`: default paths and hyperparameters
- `datasets/paired`: synthetic paired dataset output
- `weights/`: segmentation weights (optional manual placement)
- `outputs/`: logs, metrics, qualitative results
- `checkpoints/`: model checkpoints

## 1) Synthesize paired dataset
```powershell
python data\synthesize_pairs.py --config configs\default.yaml --max-images 2000 --strategy mixed
```
Notes:
- `--strategy` supports `global_hsv`, `semantic_regions`, or `mixed`.
- `--max-images` controls the number of source images sampled from the raw folder.
- Segmentation runs once per input image and saves label maps in `datasets/paired/masks/`.
  The current semantic groups are derived from the 21-class VOC labels (person/animal/vehicle/indoor/background).

## 2) Train (two settings for ablation)

A) No semantics (RGB only):
```powershell
python train.py --config configs\default.yaml --no-semantics --run-name rgb
```

B) With semantics (RGB + mask):
```powershell
python train.py --config configs\default.yaml --use-semantics --run-name sem
```

Checkpoints are saved to:
- `checkpoints/rgb_best.pth`, `checkpoints/rgb_last.pth`
- `checkpoints/sem_best.pth`, `checkpoints/sem_last.pth`

Training logs and samples:
- `outputs/metrics/training_log_rgb.csv`
- `outputs/metrics/training_log_sem.csv`
- `outputs/qualitative/train_samples_rgb.jpg`
- `outputs/qualitative/train_samples_sem.jpg`

## 3) Inference

Single model:
```powershell
python infer.py --config configs\default.yaml --checkpoint checkpoints\sem_best.pth --use-semantics
```

Ablation comparison (grid: input / mask / pred(rgb) / pred(sem) / target):
```powershell
python infer.py --config configs\default.yaml --ablation --checkpoint-no-sem checkpoints\rgb_best.pth --checkpoint-sem checkpoints\sem_best.pth
```

Outputs are saved to:
- `outputs/qualitative/`

## 4) Evaluation

Single model:
```powershell
python eval.py --config configs\default.yaml --checkpoint checkpoints\sem_best.pth --use-semantics
```

Ablation:
```powershell
python eval.py --config configs\default.yaml --ablation --checkpoint-no-sem checkpoints\rgb_best.pth --checkpoint-sem checkpoints\sem_best.pth
```

Metrics are saved to:
- `outputs/metrics/results.csv`

## Notes on segmentation weights
- If network access is available, torchvision will auto-download pretrained weights.
- For offline use, place the weights at `weights/segmentation_deeplabv3_resnet50.pth`.
- See `weights/README.md` for details.
