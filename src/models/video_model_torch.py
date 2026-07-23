"""
PyTorch Video Deepfake Model
CNN (MobileNetV2) → BiLSTM → Attention → Dense → Sigmoid

Why PyTorch instead of TensorFlow for this model:
  TF 2.15 / Keras 3 has a graph-tracing bug when a functional model
  (MobileNetV2) is called inside a tf.function (the training step).
  The workaround is run_eagerly=True, which disables GPU graph compilation
  and makes training 10-20x slower.
  PyTorch has no such issue — the same reshape→CNN→reshape pattern
  runs natively on GPU without any workaround.
"""
import torch
import torch.nn as nn
from torchvision import models


class AttentionLayer(nn.Module):
    """Soft attention over the sequence dimension."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch, seq, hidden)
        scores  = self.weight(x).squeeze(-1)       # (batch, seq)
        weights = torch.softmax(scores, dim=-1)    # (batch, seq)
        context = torch.einsum('bs,bsd->bd', weights, x)  # (batch, hidden)
        return context


class VideoDeepfakeModel(nn.Module):
    """
    Input  : (batch, seq, C, H, W)  — float32 in [0, 1]
               C=3, H=W=224
    Output : (batch, 1)             — raw logit (apply sigmoid for probability)
    """

    def __init__(self, sequence_length: int = 20, fine_tune: bool = False):
        super().__init__()
        self.sequence_length = sequence_length

        # ── MobileNetV2 backbone ───────────────────────────────────────────
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        # Keep only the feature extractor (drop the classifier head)
        self.backbone = nn.Sequential(
            mobilenet.features,           # output: (N, 1280, 7, 7)
            nn.AdaptiveAvgPool2d((1, 1)), # output: (N, 1280, 1, 1)
            nn.Flatten()                  # output: (N, 1280)
        )

        for param in self.backbone.parameters():
            param.requires_grad = fine_tune

        # ── Temporal model ─────────────────────────────────────────────────
        self.bilstm1 = nn.LSTM(
            input_size=1280, hidden_size=256,
            batch_first=True, bidirectional=True
        )
        self.dropout1 = nn.Dropout(0.4)

        self.bilstm2 = nn.LSTM(
            input_size=512, hidden_size=128,
            batch_first=True, bidirectional=True
        )

        self.attention = AttentionLayer(hidden_size=256)  # 128 × 2 directions

        # ── Classifier ─────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            # No Sigmoid here — use BCEWithLogitsLoss for numerical stability.
            # Call torch.sigmoid(output) at inference time.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, C, H, W)
        batch_size, seq_len, C, H, W = x.shape

        # Merge batch + seq so CNN sees a plain image batch
        x_flat   = x.view(batch_size * seq_len, C, H, W)
        features = self.backbone(x_flat)                        # (batch*seq, 1280)
        features = features.view(batch_size, seq_len, -1)       # (batch, seq, 1280)

        # Temporal processing
        out, _ = self.bilstm1(features)                         # (batch, seq, 512)
        out    = self.dropout1(out)
        out, _ = self.bilstm2(out)                              # (batch, seq, 256)

        context = self.attention(out)                            # (batch, 256)
        return self.classifier(context)                          # (batch, 1)

    # ── Fine-tune helpers ──────────────────────────────────────────────────

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_top_backbone_layers(self, n_layers: int = 4):
        """
        Unfreeze the last `n_layers` children of backbone.features so the
        CNN can adapt to deepfake-specific visual patterns.
        BatchNorm parameters are kept frozen to preserve batch statistics.
        """
        feature_children = list(self.backbone[0].children())
        total = len(feature_children)
        for i, child in enumerate(feature_children):
            unfreeze = (i >= total - n_layers)
            for param in child.parameters():
                # Keep BN frozen even in unfrozen blocks
                if not isinstance(child, nn.BatchNorm2d):
                    param.requires_grad = unfreeze

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Video Model] Unfrozen last {n_layers}/{total} backbone blocks. "
              f"Trainable params: {trainable:,}")


class PyTorchVideoWrapper:
    """
    Wraps a trained VideoDeepfakeModel so it has the same .predict() interface
    as a Keras model.  This lets DeepfakeEnsemble use it unchanged.

    ensemble.predict_video() calls:
        video_model.predict(np.expand_dims(sequence, 0), verbose=0)[0][0]

    This wrapper handles the numpy I/O and (H,W,C) → (C,H,W) transposition.
    """

    def __init__(self, model: VideoDeepfakeModel, device: str = 'cpu'):
        self.model  = model
        self.device = torch.device(device)
        self.model.eval()
        self.model.to(self.device)

    def predict(self, x: 'np.ndarray', verbose: int = 0) -> 'np.ndarray':
        """
        x : numpy array (batch, seq, H, W, C)  float32 in [0, 1]
        Returns numpy array (batch, 1)
        """
        import numpy as np
        # (batch, seq, H, W, C)  →  (batch, seq, C, H, W)
        x_pt = torch.tensor(x.transpose(0, 1, 4, 2, 3), dtype=torch.float32)
        x_pt = x_pt.to(self.device)
        with torch.no_grad():
            logits = self.model(x_pt)
            probs  = torch.sigmoid(logits)
        return probs.cpu().numpy()

    @classmethod
    def load(cls, path: str, sequence_length: int = 20, device: str = 'cpu'):
        """Load a saved checkpoint produced by train_video_torch.py."""
        ckpt  = torch.load(path, map_location=device)
        seq   = ckpt.get('sequence_length', sequence_length)
        model = VideoDeepfakeModel(sequence_length=seq, fine_tune=False)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"[Video Model] Loaded PyTorch checkpoint from '{path}' "
              f"(val_auc={ckpt.get('val_auc', '?'):.4f})")
        return cls(model, device=device)
