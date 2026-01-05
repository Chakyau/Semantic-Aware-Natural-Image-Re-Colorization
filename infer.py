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
from torchvision.transforms import functional as TF
from torch.utils.data import DataLoader

from data.dataset import PairedRecolorDataset
from models.recolor_net import UNet
from utils.io import get_device, load_config
from utils.vis import colorize_mask, make_grid


def _parse_args():
    parser = argparse.ArgumentParser(description="Inference for recolor model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoint-no-sem", default=None)
    parser.add_argument("--checkpoint-sem", default=None)
    parser.add_argument("--use-semantics", action="store_true")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=None)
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


def main():
    args = _parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)

    num_samples = args.num_samples or cfg["infer"]["num_samples"]
    out_dir = Path(cfg["paths"]["outputs_dir"]) / "qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)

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

        count = 0
        for img, tgt, sem, image_id in loader:
            if count >= num_samples:
                break
            img = img.to(device)
            tgt = tgt.to(device)
            sem = sem.to(device)

            with torch.no_grad():
                pred_rgb = model_rgb(img)
                pred_sem = model_sem(build_inputs(img, sem, cfg, True))

            mask = sem[0]
            if cfg["model"]["semantic_mode"] == "onehot":
                mask = torch.argmax(mask, dim=0).cpu().numpy().astype(np.uint8)
            else:
                mask = mask.squeeze(0).cpu().numpy().astype(np.uint8)

            images = [
                TF.to_pil_image(img[0].cpu()),
                colorize_mask(mask),
                TF.to_pil_image(pred_rgb[0].cpu()),
                TF.to_pil_image(pred_sem[0].cpu()),
                TF.to_pil_image(tgt[0].cpu()),
            ]
            grid = make_grid(images, cols=5)
            grid.save(out_dir / f"{image_id[0]}_ablation.jpg")
            count += 1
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

        count = 0
        for img, tgt, sem, image_id in loader:
            if count >= num_samples:
                break
            img = img.to(device)
            tgt = tgt.to(device)
            if use_semantics:
                sem = sem.to(device)
            with torch.no_grad():
                pred = model(build_inputs(img, sem, cfg, use_semantics))

            images = [TF.to_pil_image(img[0].cpu())]
            if use_semantics:
                mask = sem[0]
                if cfg["model"]["semantic_mode"] == "onehot":
                    mask = torch.argmax(mask, dim=0).cpu().numpy().astype(np.uint8)
                else:
                    mask = mask.squeeze(0).cpu().numpy().astype(np.uint8)
                images.append(colorize_mask(mask))
            images.extend([TF.to_pil_image(pred[0].cpu()), TF.to_pil_image(tgt[0].cpu())])

            cols = 4 if sem is not None else 3
            grid = make_grid(images, cols=cols)
            grid.save(out_dir / f"{image_id[0]}.jpg")
            count += 1

    print(f"Saved qualitative results to {out_dir}")


if __name__ == "__main__":
    main()
