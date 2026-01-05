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
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.transforms import functional as TF
from tqdm import tqdm

from data.dataset import PairedRecolorDataset
from models.recolor_net import UNet
from utils.io import ensure_dirs, get_device, load_config, seed_everything, write_csv
from utils.vis import colorize_mask, make_grid


def _parse_args():
    parser = argparse.ArgumentParser(description="Train recolor model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--use-semantics", action="store_true")
    parser.add_argument("--no-semantics", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def charbonnier_loss(pred, target, eps=1e-3):
    return torch.mean(torch.sqrt((pred - target) ** 2 + eps * eps))


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.layers = nn.Sequential(*list(vgg)[:16]).eval()
        for p in self.layers.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1, 3, 1, 1)
        pred_n = (pred - mean) / std
        target_n = (target - mean) / std
        f_pred = self.layers(pred_n)
        f_tgt = self.layers(target_n)
        return torch.mean(torch.abs(f_pred - f_tgt))


def build_inputs(img, sem, cfg, use_semantics):
    if not use_semantics:
        return img
    if cfg["model"]["semantic_mode"] == "label":
        sem = sem / max(cfg["model"]["num_classes"] - 1, 1)
    return torch.cat([img, sem], dim=1)


def save_samples(loader, model, cfg, device, out_path, use_semantics):
    model.eval()
    images = []
    for idx, (img, tgt, sem, image_id) in enumerate(loader):
        if idx >= cfg["infer"]["num_samples"]:
            break
        img = img.to(device)
        tgt = tgt.to(device)
        if use_semantics:
            sem = sem.to(device)
        inputs = build_inputs(img, sem, cfg, use_semantics)
        with torch.no_grad():
            pred = model(inputs)
        for b in range(img.size(0)):
            inp = TF.to_pil_image(img[b].cpu())
            out = TF.to_pil_image(pred[b].cpu())
            gt = TF.to_pil_image(tgt[b].cpu())
            images.extend([inp, out, gt])
            if use_semantics:
                mask = sem[b]
                if cfg["model"]["semantic_mode"] == "onehot":
                    mask = torch.argmax(mask, dim=0).cpu().numpy().astype(np.uint8)
                else:
                    mask = mask.squeeze(0).cpu().numpy().astype(np.uint8)
                images.append(colorize_mask(mask))
    if images:
        grid = make_grid(images, cols=4)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        grid.save(out_path)


def main():
    args = _parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["dataset"]["seed"])

    use_semantics = cfg["train"]["use_semantics"]
    if args.use_semantics:
        use_semantics = True
    if args.no_semantics:
        use_semantics = False

    device = get_device(args.device)
    run_name = args.run_name or ("sem" if use_semantics else "rgb")

    dataset_root = cfg["paths"]["paired_dir"]
    train_ds = PairedRecolorDataset(
        dataset_root,
        split="train",
        use_semantics=use_semantics,
        semantic_mode=cfg["model"]["semantic_mode"],
        num_classes=cfg["model"]["num_classes"],
    )
    val_ds = PairedRecolorDataset(
        dataset_root,
        split="val",
        use_semantics=use_semantics,
        semantic_mode=cfg["model"]["semantic_mode"],
        num_classes=cfg["model"]["num_classes"],
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
    )

    in_channels = 3
    if use_semantics:
        in_channels += cfg["model"]["num_classes"] if cfg["model"]["semantic_mode"] == "onehot" else 1

    model = UNet(in_channels, base_channels=cfg["model"]["base_channels"]).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    if cfg["train"]["loss"] == "charbonnier":
        base_loss = charbonnier_loss
    else:
        base_loss = nn.L1Loss()

    perceptual = None
    if cfg["train"]["use_perceptual"]:
        perceptual = PerceptualLoss().to(device)

    ensure_dirs(cfg["paths"]["checkpoints_dir"], cfg["paths"]["outputs_dir"])

    best_val = float("inf")
    log_rows = []

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        running = 0.0
        for step, (img, tgt, sem, _) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            img = img.to(device)
            tgt = tgt.to(device)
            if sem is not None:
                sem = sem.to(device)

            inputs = build_inputs(img, sem, cfg, use_semantics)
            pred = model(inputs)
            loss = base_loss(pred, tgt)
            if perceptual is not None:
                loss = loss + cfg["train"]["perceptual_weight"] * perceptual(pred, tgt)

            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()

            if (step + 1) % cfg["train"]["log_interval"] == 0:
                avg_loss = running / (step + 1)
                log_rows.append([epoch + 1, step + 1, avg_loss])

        model.eval()
        val_losses = []
        with torch.no_grad():
            for img, tgt, sem, _ in val_loader:
                img = img.to(device)
                tgt = tgt.to(device)
                if sem is not None:
                    sem = sem.to(device)
                inputs = build_inputs(img, sem, cfg, use_semantics)
                pred = model(inputs)
                val_losses.append(base_loss(pred, tgt).item())

        val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        log_rows.append([epoch + 1, "val", val_loss])

        last_path = os.path.join(cfg["paths"]["checkpoints_dir"], f"{run_name}_last.pth")
        torch.save(model.state_dict(), last_path)
        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(cfg["paths"]["checkpoints_dir"], f"{run_name}_best.pth")
            torch.save(model.state_dict(), best_path)

    log_path = os.path.join(cfg["paths"]["outputs_dir"], "metrics", f"training_log_{run_name}.csv")
    write_csv(log_path, ["epoch", "step", "loss"], log_rows)

    sample_path = os.path.join(cfg["paths"]["outputs_dir"], "qualitative", f"train_samples_{run_name}.jpg")
    sample_loader = DataLoader(val_ds, batch_size=2, shuffle=True)
    save_samples(sample_loader, model, cfg, device, sample_path, use_semantics)
    print(f"Training complete. Logs: {log_path}")


if __name__ == "__main__":
    main()
