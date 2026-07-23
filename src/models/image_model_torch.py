"""
PyTorch Image Deepfake Model
MobileNetV2 → GlobalAvgPool → Dense(256/128) → Dense(1)

Mirrors the Keras image_model.py architecture exactly.
Output is a raw logit; apply torch.sigmoid() for probability.
"""
import torch
import torch.nn as nn
from torchvision import models
import numpy as np


class ImageDeepfakeModel(nn.Module):
    """
    Input  : (batch, 3, 224, 224)  float32 in [0, 1]
    Output : (batch, 1)            raw logit — apply sigmoid for probability
    """

    def __init__(self, fine_tune: bool = False, fine_tune_from_layer: int = 100):
        super().__init__()

        # ── MobileNetV2 backbone ───────────────────────────────────────────
        mobilenet = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
        self.backbone = nn.Sequential(
            mobilenet.features,            # (N, 1280, 7, 7)
            nn.AdaptiveAvgPool2d((1, 1)),  # (N, 1280, 1, 1)
            nn.Flatten()                   # (N, 1280)
        )

        # Freeze backbone by default
        for param in self.backbone.parameters():
            param.requires_grad = False

        if fine_tune:
            self._unfreeze_from(fine_tune_from_layer)

        # ── Classifier head ─────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),

            nn.Linear(128, 1),
            # No sigmoid — use BCEWithLogitsLoss during training.
            # Apply torch.sigmoid() at inference.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)        # (batch, 1280)
        return self.classifier(features)   # (batch, 1)

    # ── Helpers ────────────────────────────────────────────────────────────

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def _unfreeze_from(self, layer_index: int):
        """
        Unfreeze parameters starting from `layer_index` inside backbone.features.
        Mirrors Keras fine_tune_from logic: first `layer_index` layers stay frozen.
        BatchNorm layers are always kept frozen.
        """
        all_layers = list(self.backbone[0].children())   # backbone[0] = features
        unfrozen = 0
        for i, layer in enumerate(all_layers):
            should_unfreeze = (i >= layer_index)
            for param in layer.parameters():
                if not isinstance(layer, nn.BatchNorm2d):
                    param.requires_grad = should_unfreeze
            if should_unfreeze:
                unfrozen += 1

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Image Model] Fine-tuning from layer {layer_index}. "
              f"Unfrozen blocks: {unfrozen}/{len(all_layers)}. "
              f"Trainable params: {trainable:,}")

    def unfreeze_top_blocks(self, n: int = 3):
        """Unfreeze the last `n` feature blocks for Phase 2 fine-tuning."""
        all_layers = list(self.backbone[0].children())
        total = len(all_layers)
        unfrozen = 0
        for i, layer in enumerate(all_layers):
            if i >= total - n:
                for param in layer.parameters():
                    if not isinstance(layer, nn.BatchNorm2d):
                        param.requires_grad = True
                unfrozen += 1
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Image Model] Unfrozen last {unfrozen}/{total} blocks. "
              f"Trainable params: {trainable:,}")


# ── GradCAM for PyTorch ────────────────────────────────────────────────────────

class GradCAMTorch:
    """
    Grad-CAM implementation for ImageDeepfakeModel.

    Hooks into the last Conv layer of MobileNetV2 (backbone[0][-1]) to
    capture intermediate feature maps and their gradients.

    Usage:
        gradcam = GradCAMTorch(model)
        heatmap = gradcam.get_heatmap(img_tensor)   # (224, 224) float in [0,1]
    """

    def __init__(self, model: ImageDeepfakeModel, device: str = 'cpu'):
        self.model  = model.eval()
        self.device = torch.device(device)
        self._activations: torch.Tensor = None
        self._gradients:   torch.Tensor = None

        # Target: the last feature block of MobileNetV2
        target_layer = list(model.backbone[0].children())[-1]
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradients(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def get_heatmap(self, img_tensor: torch.Tensor) -> np.ndarray:
        """
        img_tensor : (1, 3, 224, 224)  float32 on the correct device
        Returns    : (224, 224)        heatmap in [0, 1]
        """
        import torch.nn.functional as F

        img_tensor = img_tensor.to(self.device).requires_grad_(True)

        # enable_grad() in case this is called inside a torch.no_grad() context
        with torch.enable_grad():
            self.model.zero_grad()
            logit = self.model(img_tensor)   # (1, 1)
            logit[0, 0].backward()           # must reduce to scalar before backward()

        # Global-average the gradient channels -> channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam     = (weights * self._activations).sum(dim=1)         # (1, H, W)
        cam     = F.relu(cam).squeeze(0).cpu().numpy()             # (H, W)

        # Normalise to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        import cv2
        cam = cv2.resize(cam, (224, 224))
        return cam



# ── Ensemble-compatible wrapper ────────────────────────────────────────────────

class PyTorchImageWrapper:
    """
    Wraps ImageDeepfakeModel so it has the same .predict() interface as a
    Keras model, allowing DeepfakeEnsemble to use it without any changes.

    ensemble.predict_image() calls:
        self.image_model.predict(img_batch, verbose=0)[0][0]

    where img_batch is (1, 224, 224, 3) numpy in [0, 1].
    """

    def __init__(self, model: ImageDeepfakeModel, device: str = 'cpu'):
        self.model  = model
        self.device = torch.device(device)
        self.model.eval()
        self.model.to(self.device)

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        """
        x : (batch, 224, 224, 3)  HWC float32 in [0, 1]   ← Keras convention
        Returns numpy (batch, 1)
        """
        # HWC → CHW
        x_pt = torch.tensor(x.transpose(0, 3, 1, 2), dtype=torch.float32)
        x_pt = x_pt.to(self.device)
        with torch.no_grad():
            logits = self.model(x_pt)
            probs  = torch.sigmoid(logits)
        return probs.cpu().numpy()

    @classmethod
    def load(cls, path: str, device: str = 'cpu'):
        """Load a saved .pt checkpoint produced by train_image_torch.py."""
        ckpt  = torch.load(path, map_location=device)
        model = ImageDeepfakeModel(fine_tune=False)
        model.load_state_dict(ckpt['model_state_dict'])
        val_auc = ckpt.get('val_auc', 'N/A')
        print(f"[Image Model] Loaded PyTorch checkpoint from '{path}' "
              f"(val_auc={val_auc})")
        return cls(model, device=device)
