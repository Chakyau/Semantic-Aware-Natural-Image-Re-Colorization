from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights


class SegmentationModel:
    def __init__(self, weights_dir: str, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model, self.preprocess = self._build_model(weights_dir)
        self.model.to(self.device)
        self.model.eval()

    def _build_model(self, weights_dir: str):
        weights_path = Path(weights_dir) / "segmentation_deeplabv3_resnet50.pth"
        if weights_path.exists():
            model = deeplabv3_resnet50(weights=None)
            state = torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state)
            preprocess = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            return model, preprocess

        try:
            weights = DeepLabV3_ResNet50_Weights.DEFAULT
            model = deeplabv3_resnet50(weights=weights)
            preprocess = weights.transforms()
            return model, preprocess
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained segmentation weights. "
                "If you are offline, place the state dict at weights/segmentation_deeplabv3_resnet50.pth."
            ) from exc

    @torch.no_grad()
    def predict(self, image) -> np.ndarray:
        orig_w, orig_h = image.size
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        output = self.model(tensor)["out"]
        if output.shape[-2:] != (orig_h, orig_w):
            output = torch.nn.functional.interpolate(
                output, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
        label_map = output.argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)
        return label_map
