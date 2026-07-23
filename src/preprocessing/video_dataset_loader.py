import os
import cv2
import numpy as np
from tensorflow.keras.utils import Sequence
from src.preprocessing.frame_extractor import FrameExtractor
from src.preprocessing.face_detector import FaceDetector


class VideoDataset(Sequence):
    def __init__(self, dataset_dir, batch_size=8, sequence_length=20,
                 frame_interval=10, augment=False):

        self.batch_size     = batch_size
        self.sequence_length = sequence_length
        self.augment        = augment

        self.extractor = FrameExtractor(
            frame_interval=frame_interval,
            max_frames=sequence_length * 2
        )
        self.detector = FaceDetector()

        self.samples = []

        real_dir = os.path.join(dataset_dir, 'real')
        fake_dir = os.path.join(dataset_dir, 'fake')

        for vid in os.listdir(real_dir):
            if vid.endswith(('.mp4', '.avi', '.mov')):
                self.samples.append((os.path.join(real_dir, vid), 0))  # 0 = real

        for vid in os.listdir(fake_dir):
            if vid.endswith(('.mp4', '.avi', '.mov')):
                self.samples.append((os.path.join(fake_dir, vid), 1))  # 1 = fake

        np.random.shuffle(self.samples)
        print(f"Found {len(self.samples)} videos in {dataset_dir}")

    # ── Length ─────────────────────────────────────────────────────────────────
    def __len__(self):
        return max(1, len(self.samples) // self.batch_size)

    # ── Batch fetching ─────────────────────────────────────────────────────────
    def __getitem__(self, idx):
        """
        Returns (sequences, labels) with shape:
          sequences : (n, sequence_length, 224, 224, 3)  float32 in [0, 1]
          labels    : (n,)                               float32  0=real / 1=fake

        NEVER returns an empty batch (n=0). When all videos in a batch fail
        face detection, we search subsequent batches until we find valid data.
        This is critical: calling MobileNetV2 with 0-sample input causes a
        Keras 3 shape-validation error (bn_Conv1 gets (0,224,224,3) instead
        of (0,112,112,32)), crashing training immediately.
        """
        total_batches = len(self)

        for attempt in range(total_batches):
            search_idx = (idx + attempt) % total_batches
            batch = self.samples[
                search_idx * self.batch_size : (search_idx + 1) * self.batch_size
            ]

            sequences, labels = [], []
            for video_path, label in batch:
                seq = self._process_video(video_path)
                if seq is not None:
                    sequences.append(seq)
                    labels.append(label)

            if sequences:
                if attempt > 0:
                    print(f"[VideoDataset] Batch {idx} empty — "
                          f"used batch {search_idx} instead.")
                return (
                    np.array(sequences, dtype=np.float32),
                    np.array(labels,    dtype=np.float32)
                )

        # Absolute fallback: all batches empty — return 1 dummy sample so
        # training doesn't crash. The loss value will be meaningless for this
        # step, but the run continues.
        print("[VideoDataset] WARNING: No valid video found in the entire dataset! "
              "Check that videos contain detectable faces.")
        return (
            np.zeros((1, self.sequence_length, 224, 224, 3), dtype=np.float32),
            np.zeros((1,), dtype=np.float32)
        )

    # ── Video processing ───────────────────────────────────────────────────────
    def _process_video(self, video_path):
        """
        Extracts a fixed-length face sequence from a video.

        Face detection:
          - Tries MediaPipe face detection first.
          - If fewer than 1 face found, falls back to a centre-crop of each
            frame (handles datasets where videos are already face-cropped or
            where the detector can't find a face in every frame).

        Returns np.ndarray of shape (sequence_length, 224, 224, 3), float32
        in [0, 1], or None if the video cannot be read at all.
        """
        try:
            frames = self.extractor.extract(video_path)

            if not frames:
                print(f"Skipping {video_path} — no frames extracted")
                return None

            # ── Attempt 1: face detection ───────────────────────────────────
            faces = self.detector.process_frames(frames)

            # ── Attempt 2: centre-crop fallback ────────────────────────────
            # Many deepfake datasets already contain face-cropped videos so
            # MediaPipe can't detect a "face in context". Use the full frame.
            if len(faces) < 1:
                print(f"[VideoDataset] No faces in {os.path.basename(video_path)} "
                      f"— using centre-crop fallback.")
                faces = []
                for frame in frames[:self.sequence_length * 2]:
                    h, w = frame.shape[:2]
                    crop_size = min(h, w)
                    y1 = (h - crop_size) // 2
                    x1 = (w - crop_size) // 2
                    crop = frame[y1 : y1 + crop_size, x1 : x1 + crop_size]
                    faces.append(cv2.resize(crop, (224, 224)))

            if len(faces) < 1:
                print(f"Skipping {video_path} — no usable frames")
                return None

            sequence = self._get_fixed_sequence(faces)
            sequence = sequence.astype(np.float32) / 255.0

            if self.augment:
                sequence = self._augment_sequence(sequence)

            return sequence

        except Exception as e:
            print(f"Error processing {video_path}: {e}")
            return None

    # ── Helpers ────────────────────────────────────────────────────────────────
    def _get_fixed_sequence(self, faces):
        n      = len(faces)
        target = self.sequence_length

        if n >= target:
            indices = np.linspace(0, n - 1, target, dtype=int)
            return np.array([faces[i] for i in indices])
        else:
            sequence = list(faces)
            while len(sequence) < target:
                sequence.append(faces[-1])   # pad with last frame
            return np.array(sequence)

    def _augment_sequence(self, sequence):
        if np.random.rand() > 0.5:
            sequence = sequence[:, :, ::-1, :]   # horizontal flip

        factor = np.random.uniform(0.8, 1.2)
        sequence = np.clip(sequence * factor, 0, 1)

        return sequence