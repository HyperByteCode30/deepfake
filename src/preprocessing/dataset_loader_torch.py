"""
PyTorch Dataset for image deepfake detection.

Same face detection + preprocessing pipeline as Keras DeepfakeDataset,
but returns CHW tensors compatible with torchvision models.
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.face_detector import FaceDetector


class ImageDatasetTorch(Dataset):

    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

    def __init__(
        self,
        dataset_dir: str,
        target_size: tuple = (224, 224),
        augment: bool = False,
    ):
        self.target_size = target_size
        self.augment     = augment
        self.detector    = FaceDetector()

        self.samples: list = []

        real_dir = os.path.join(dataset_dir, 'real')
        fake_dir = os.path.join(dataset_dir, 'fake')

        for fname in os.listdir(real_dir):
            if os.path.splitext(fname)[1].lower() in self.EXTENSIONS:
                self.samples.append((os.path.join(real_dir, fname), 0))

        for fname in os.listdir(fake_dir):
            if os.path.splitext(fname)[1].lower() in self.EXTENSIONS:
                self.samples.append((os.path.join(fake_dir, fname), 1))

        np.random.shuffle(self.samples)
        print(f"[ImageDatasetTorch] {len(self.samples)} images in {dataset_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        img = self._load(img_path)
        if img is None:
            # Zero tensor for corrupt/unreadable images
            img = np.zeros((3, *self.target_size), dtype=np.float32)
        return (
            torch.tensor(img,   dtype=torch.float32),
            torch.tensor(label, dtype=torch.float32),
        )

    # ── Internal helpers ───────────────────────────────────────────────────

    def _load(self, img_path: str):
        img = cv2.imread(img_path)
        if img is None:
            return None

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Face detection (same as Keras dataset_loader.py)
        face = self.detector.detect_and_crop(img_rgb, target_size=self.target_size)
        if face is None:
            # Fallback: centre-square crop
            h, w = img_rgb.shape[:2]
            s    = min(h, w)
            y1   = (h - s) // 2
            x1   = (w - s) // 2
            face = cv2.resize(img_rgb[y1:y1+s, x1:x1+s], self.target_size)

        if self.augment:
            face = self._augment(face)

        # Normalize [0,255] → [0,1] and HWC → CHW
        face = face.astype(np.float32) / 255.0
        face = face.transpose(2, 0, 1)   # (H, W, C) → (C, H, W)
        return face

    def _augment(self, img: np.ndarray) -> np.ndarray:
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)                            # horizontal flip
        factor = np.random.uniform(0.8, 1.2)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        return img
