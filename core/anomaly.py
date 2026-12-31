"""Small pretrained-feature patch bank, inspired by PatchCore, not the full paper implementation.

No training gradients; threshold fitted on held-out NORMAL images only. Scores are distances,
not calibrated probabilities. The domain is the normal-image set supplied by the user.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from core.inference import ModelUnavailable


class PatchBank:
    def __init__(self, backbone=None):
        import torch
        import torchvision.models as models

        torch.set_num_threads(4)
        if backbone is None:
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            backbone = torch.nn.Sequential(
                resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1, resnet.layer2
            )
        self.backbone = backbone.eval()
        self.bank = None
        self.threshold = None
        self.version = "patch-bank-resnet18-v1"
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    def features(self, image):
        import torch

        image = cv2.resize(image, (224, 224))
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255
        with torch.inference_mode():
            features = self.backbone((tensor - self.mean) / self.std)
            features = torch.nn.functional.avg_pool2d(features, 3, 1, 1)
        return features.squeeze(0).permute(1, 2, 0).reshape(-1, features.shape[1]).contiguous()

    def distances(self, features):
        import torch

        with torch.inference_mode():
            return (
                torch.cdist(features.unsqueeze(0), self.bank.unsqueeze(0))[0].min(dim=1).values.cpu().numpy()
            )

    def fit(self, images, validation_images, max_patches=4096, seed=42):
        import torch

        rng = np.random.default_rng(seed)
        patches = []
        for image in images:
            feature = self.features(image)
            indices = rng.choice(len(feature), min(64, len(feature)), replace=False)
            patches.append(feature[indices])
        if not patches:
            raise ValueError("At least one normal training image is required")
        pool = torch.cat(patches)
        self.bank = pool[rng.choice(len(pool), min(max_patches, len(pool)), replace=False)].clone()
        scores = [float(self.distances(self.features(image)).max()) for image in validation_images]
        if len(scores) < 2:
            raise ValueError("At least two held-out normal validation images are required")
        self.threshold = max(1e-6, float(np.quantile(scores, 0.99)))
        return {
            "normal_validation_scores": scores,
            "selection": "99th percentile of held-out normal image maximum patch distances",
        }

    def predict(self, image):
        if self.bank is None or self.threshold is None:
            raise ModelUnavailable("Anomaly patch bank is not fitted")
        distances = self.distances(self.features(image))
        side = int(np.sqrt(len(distances)))
        heatmap = distances.reshape(side, side)
        binary = np.uint8(cv2.resize(heatmap, (image.shape[1], image.shape[0])) > self.threshold)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        detections = []
        for index in range(1, count):
            x, y, width, height, area = (int(v) for v in stats[index])
            if area >= 8:
                detections.append(
                    {
                        "class_id": -1,
                        "class_name": "anomaly",
                        "confidence": None,
                        "box": [x, y, x + width, y + height],
                    }
                )
        return float(distances.max()), np.clip(heatmap / (2 * self.threshold), 0, 1), detections

    def save(self, directory: Path, extra=None):
        import torch

        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "bank.npy", self.bank.numpy(), allow_pickle=False)
        torch.save(self.backbone.state_dict(), directory / "backbone.pt")
        metadata = {
            "version": self.version,
            "threshold": self.threshold,
            "feature_dim": self.bank.shape[1],
            "bank_sha256": hashlib.sha256((directory / "bank.npy").read_bytes()).hexdigest(),
            "backbone_sha256": hashlib.sha256((directory / "backbone.pt").read_bytes()).hexdigest(),
            "method": "Random-sampled ResNet18 layer2 patch bank; not full PatchCore",
            **(extra or {}),
        }
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))

    @classmethod
    def load(cls, directory: Path):
        import torch
        import torchvision.models as models

        metadata = json.loads((directory / "metadata.json").read_text())
        for filename, key in [("bank.npy", "bank_sha256"), ("backbone.pt", "backbone_sha256")]:
            if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != metadata[key]:
                raise ModelUnavailable("Anomaly artifact checksum mismatch")
        resnet = models.resnet18(weights=None)
        model = cls(
            torch.nn.Sequential(
                resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1, resnet.layer2
            )
        )
        model.backbone.load_state_dict(
            torch.load(directory / "backbone.pt", map_location="cpu", weights_only=True)
        )
        bank = np.load(directory / "bank.npy", allow_pickle=False)
        if bank.ndim != 2 or bank.shape[1] != 128 or len(bank) > 16384 or not np.isfinite(bank).all():
            raise ModelUnavailable("Invalid anomaly feature bank")
        model.bank = torch.from_numpy(bank.astype(np.float32))
        model.threshold = float(metadata["threshold"])
        if not np.isfinite(model.threshold) or model.threshold <= 0:
            raise ModelUnavailable("Invalid anomaly threshold")
        model.version = f"patch-bank-resnet18-v1-{metadata['bank_sha256'][:12]}"
        return model
