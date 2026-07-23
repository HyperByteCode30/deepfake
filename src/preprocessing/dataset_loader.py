import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import cv2 as cv
from tensorflow.keras.utils import Sequence
from src.preprocessing.face_detector import FaceDetector

class DeepfakeDataset(Sequence):
    def __init__(self, dataset_dir, batch_size = 32, target_size = (224, 224), augment = False):

        self.batch_size = batch_size
        self.target_size = target_size
        self.augment = augment
        self.detector = FaceDetector()

        self.samples = []

        real_dir = os.path.join(dataset_dir, 'real')
        fake_dir = os.path.join(dataset_dir, 'fake')  # Fix: os.apth -> os.path

        for img_name in os.listdir(real_dir):  # Fix: os.list_dir -> os.listdir
            self.samples.append((os.path.join(real_dir, img_name), 0))

        for img_name in os.listdir(fake_dir):
            self.samples.append((os.path.join(fake_dir, img_name), 1))  # Fix: label 0 -> 1 for fake

        np.random.shuffle(self.samples)
        print(f"Loaded {len(self.samples)} from {dataset_dir}")

    def __len__(self):  # Fix: was incorrectly indented inside __init__
        return (len(self.samples)) // self.batch_size

    def __getitem__(self, idx):  # Fix: was incorrectly indented inside __init__
        batch = self.samples[idx * self.batch_size : (idx+1) * self.batch_size]  # Fix: batch_size -> self.batch_size

        images = []
        labels = []

        for img_path , label in batch :
            img = self._load_and_process(img_path)

            if img is not None:
                images.append(img)
                labels.append(label)
            
        return np.array(images), np.array(labels)

    def _load_and_process(self, img_path):  # Fix: was incorrectly indented inside __init__

        img = cv.imread(img_path)

        if img is None:
            return None
        
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

        face = self.detector.detect_and_crop(img, target_size=self.target_size)

        if face is None:
            face = cv.resize(img, self.target_size)
        
        if self.augment:
            face = self._augment(face)
        
        face = face.astype(np.float32) / 255.0
        return face

    def _augment(self, img):  # Fix: was incorrectly indented inside __init__

        if np.random.rand() > 0.5 :
            img = cv.flip(img,1)

        factor = np.random.uniform(0.8, 1.2)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        
        return img