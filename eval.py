from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import PairedRecolorDataset
from models.recolor_net import UNet
from utils.io import get_device, load_config, write_csv
from utils.metrics import lab_l1, psnr


def _parse_args():
    parser = argparse.ArgumentParser(description="Evaluate recolor model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoint-no-sem", default=None)
    parser.add_argument("--checkpoint-sem", default=None)
    parser.add_argument("--use-semantics", action="store_true")
    parser.add_argument("--split", default="test")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def build_inputs(img, sem, cfg, use_semantics):
    if not use_semantics:
        return img
    if cfg["model"]["semantic_mode"] == "label":
        sem = sem / max(cfg["model"]["num_classes"] - 1, 1)
    return torch.cat([img, sem], dim=1)


def load_model(cfg, in_channels, checkpoint, device):
    model = UNet(in_channels, base_channels=cfg["model"]["base_channels"]).to(device)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


def eval_model(cfg, loader, model, device, use_semantics):
    psnr_scores = []
    lab_scores = []
    with torch.no_grad():
        for img, tgt, sem, _ in loader:
            img = img.to(device)
            tgt = tgt.to(device)
            if sem is not None:
                sem = sem.to(device)
            pred = model(build_inputs(img, sem, cfg, use_semantics))

            pred_np = pred[0].cpu().permute(1, 2, 0).numpy()
            tgt_np = tgt[0].cpu().permute(1, 2, 0).numpy()
            psnr_scores.append(psnr(pred_np, tgt_np))
            lab_scores.append(lab_l1(pred_np, tgt_np))

    return float(np.mean(psnr_scores)), float(np.mean(lab_scores))


def main():
    args = _parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)

    out_dir = Path(cfg["paths"]["outputs_dir"]) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    if args.ablation:
        ckpt_a = args.checkpoint_no_sem or os.path.join(cfg["paths"]["checkpoints_dir"], "rgb_best.pth")
        ckpt_b = args.checkpoint_sem or os.path.join(cfg["paths"]["checkpoints_dir"], "sem_best.pth")

        dataset = PairedRecolorDataset(
            cfg["paths"]["paired_dir"],
            split=args.split,
            use_semantics=True,
            semantic_mode=cfg["model"]["semantic_mode"],
            num_classes=cfg["model"]["num_classes"],
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False)

        model_rgb = load_model(cfg, 3, ckpt_a, device)
        sem_in_ch = cfg["model"]["num_classes"] if cfg["model"]["semantic_mode"] == "onehot" else 1
        model_sem = load_model(cfg, 3 + sem_in_ch, ckpt_b, device)

        psnr_rgb, lab_rgb = eval_model(cfg, loader, model_rgb, device, use_semantics=False)
        psnr_sem, lab_sem = eval_model(cfg, loader, model_sem, device, use_semantics=True)

        results.append(["no_semantics", psnr_rgb, lab_rgb])
        results.append(["with_semantics", psnr_sem, lab_sem])
    else:
        use_semantics = args.use_semantics
        dataset = PairedRecolorDataset(
            cfg["paths"]["paired_dir"],
            split=args.split,
            use_semantics=use_semantics,
            semantic_mode=cfg["model"]["semantic_mode"],
            num_classes=cfg["model"]["num_classes"],
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        in_channels = 3
        if use_semantics:
            in_channels += cfg["model"]["num_classes"] if cfg["model"]["semantic_mode"] == "onehot" else 1
        model = load_model(cfg, in_channels, args.checkpoint, device)
        psnr_val, lab_val = eval_model(cfg, loader, model, device, use_semantics=use_semantics)
        results.append(["with_semantics" if use_semantics else "no_semantics", psnr_val, lab_val])

    out_path = out_dir / "results.csv"
    write_csv(str(out_path), ["setting", "psnr", "lab_l1"], results)

    for row in results:
        print(f"{row[0]}: PSNR={row[1]:.3f}, LabL1={row[2]:.3f}")
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()
