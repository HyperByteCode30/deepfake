"""
PyTorch Dataset for video deepfake detection.

Returns tensors of shape (seq, C, H, W) already in PyTorch channel-first format.
Face detection + sequence extraction logic is identical to VideoDataset (Keras),
so models trained here are comparable with the TF baseline.
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.frame_extractor import FrameExtractor
from src.preprocessing.face_detector import FaceDetector


class VideoDatasetTorch(Dataset):

    def __init__(
        self,
        dataset_dir: str,
        sequence_length: int = 20,
        frame_interval: int = 10,
        augment: bool = False,
    ):
        self.sequence_length = sequence_length
        self.augment         = augment

        self.extractor = FrameExtractor(
            frame_interval = frame_interval,
            max_frames     = sequence_length * 2,
        )
        self.detector = FaceDetector()

        self.samples: list = []

        real_dir = os.path.join(dataset_dir, 'real')
        fake_dir = os.path.join(dataset_dir, 'fake')

        for vid in os.listdir(real_dir):
            if vid.endswith(('.mp4', '.avi', '.mov')):
                self.samples.append((os.path.join(real_dir, vid), 0))

        for vid in os.listdir(fake_dir):
            if vid.endswith(('.mp4', '.avi', '.mov')):
                self.samples.append((os.path.join(fake_dir, vid), 1))

        np.random.shuffle(self.samples)
        print(f"[VideoDatasetTorch] Found {len(self.samples)} videos in {dataset_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        video_path, label = self.samples[idx]
        seq = self._process_video(video_path)

        if seq is None:
            # Return zero tensor so DataLoader can collate the batch cleanly.
            # The loss for this sample will be near 0.5 (random) — acceptable
            # as long as most videos process successfully.
            seq = np.zeros(
                (self.sequence_length, 3, 224, 224), dtype=np.float32
            )

        return (
            torch.tensor(seq,   dtype=torch.float32),
            torch.tensor(label, dtype=torch.float32),
        )

    # ── Internal helpers ───────────────────────────────────────────────────

    def _process_video(self, video_path: str):
        try:
            frames = self.extractor.extract(video_path)
            if not frames:
                return None

            # Primary: MediaPipe face detection
            faces = self.detector.process_frames(frames)

            # Fallback: centre-crop (handles already-cropped deepfake datasets)
            if len(faces) < 1:
                faces = []
                for frame in frames[: self.sequence_length * 2]:
                    h, w    = frame.shape[:2]
                    s       = min(h, w)
                    y1, x1  = (h - s) // 2, (w - s) // 2
                    faces.append(cv2.resize(frame[y1:y1+s, x1:x1+s], (224, 224)))

            if not faces:
                return None

            sequence = self._fixed_sequence(faces)  # (seq, 224, 224, 3)  uint8

            # Normalise  [0, 255] → [0, 1]
            sequence = sequence.astype(np.float32) / 255.0

            # HWC → CHW  (PyTorch expects channel-first)
            # (seq, H, W, C) → (seq, C, H, W)
            sequence = sequence.transpose(0, 3, 1, 2)

            # Optional augmentation — horizontal flip
            if self.augment and np.random.rand() > 0.5:
                sequence = sequence[:, :, :, ::-1].copy()

            return sequence  # (seq, 3, 224, 224)  float32

        except Exception as e:
            print(f"[VideoDatasetTorch] Error: {video_path}: {e}")
            return None

    def _fixed_sequence(self, faces: list) -> np.ndarray:
        n, target = len(faces), self.sequence_length
        if n >= target:
            idx = np.linspace(0, n - 1, target, dtype=int)
            return np.array([faces[i] for i in idx])
        seq = list(faces)
        while len(seq) < target:
            seq.append(faces[-1])
        return np.array(seq)
