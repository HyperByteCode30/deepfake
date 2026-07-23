import os
import numpy as np

from src.training.train_image_torch import train_image_model_torch  # ← PyTorch
from src.training.train_video_torch import train_video_model_torch  # ← PyTorch
from src.models.ensemble import DeepfakeEnsemble
from src.models.predictor import DeepfakePredictor


# 1. IMAGE MODEL — PyTorch, runs on GPU automatically

# Phase 1: frozen MobileNetV2 backbone  (epochs=10)
# Phase 2: fine-tune top blocks          (fine_tune_epochs=10)
# Saves:
#   checkpoints/image/best_model.pt
#   checkpoints/image/finetune/best_model.pt

train_image_model_torch(
    dataset_dir      = 'dataset/',
    batch_size       = 32,
    epochs           = 10,
    fine_tune_epochs = 10,
)
print("Image model training complete.")


# 2. VIDEO MODEL — PyTorch, runs on GPU automatically

# Phase 1: frozen MobileNetV2 backbone  (epochs=10)
# Phase 2: fine-tune top CNN blocks     (fine_tune_epochs=5)
# Saves:
#   checkpoints/video/best_model.pt
#   checkpoints/video/finetune/best_model.pt

VIDEO_DATASET_DIR = 'video_dataset'

if not os.path.isdir(VIDEO_DATASET_DIR):
    print(f"\n[Video Model] Skipping: '{VIDEO_DATASET_DIR}/' not found.")
    print("  Create video_dataset/train/real/, video_dataset/train/fake/, etc.")
else:
    train_video_model_torch(
        dataset_dir      = VIDEO_DATASET_DIR,
        sequence_length  = 20,
        batch_size       = 4,
        epochs           = 10,
        fine_tune_epochs = 5,
    )
    print("Video model training complete.")


# 3. ENSEMBLE — load both PyTorch checkpoints


from src.models.image_model_torch import PyTorchImageWrapper
from src.models.video_model_torch import PyTorchVideoWrapper

# Image: prefer fine-tuned checkpoint
IMG_CKPT_FT = 'checkpoints/image/finetune/best_model.pt'
IMG_CKPT_P1 = 'checkpoints/image/best_model.pt'
IMG_CKPT    = IMG_CKPT_FT if os.path.exists(IMG_CKPT_FT) else IMG_CKPT_P1

# Video: prefer fine-tuned checkpoint
VID_CKPT_FT = 'checkpoints/video/finetune/best_model.pt'
VID_CKPT_P1 = 'checkpoints/video/best_model.pt'
VID_CKPT    = VID_CKPT_FT if os.path.exists(VID_CKPT_FT) else VID_CKPT_P1

if not os.path.exists(IMG_CKPT):
    print(f"\n[Ensemble] Image checkpoint not found at '{IMG_CKPT}'. Train first.")
elif not os.path.exists(VID_CKPT):
    print(f"\n[Ensemble] Video checkpoint not found at '{VID_CKPT}'. Train first.")
else:
    image_model = PyTorchImageWrapper.load(IMG_CKPT)
    video_model = PyTorchVideoWrapper.load(VID_CKPT, sequence_length=20)

    ensemble = DeepfakeEnsemble(
        image_model     = image_model,
        video_model     = video_model,
        sequence_length = 20,
        strategy        = 'confidence',
    )
    predictor = DeepfakePredictor(ensemble)

    if os.path.exists('test_image.jpg'):
        result = predictor.predict('test_image.jpg')
        predictor.format_for_display(result)
    else:
        print("\n[Predictor] 'test_image.jpg' not found — skipping image demo.")

    if os.path.exists('test_video.mp4'):
        result = predictor.predict('test_video.mp4')
        predictor.format_for_display(result)
    else:
        print("[Predictor] 'test_video.mp4' not found — skipping video demo.")


# 4. API TEST 


try:
    import requests

    if os.path.exists('test_face.jpg'):
        with open('test_face.jpg', 'rb') as f:
            response = requests.post(
                'http://localhost:8000/predict/image',
                files={'file': ('test.jpg', f, 'image/jpeg')},
                timeout=30
            )
        print(response.json())

    if os.path.exists('test_video.mp4'):
        with open('test_video.mp4', 'rb') as f:
            response = requests.post(
                'http://localhost:8000/predict/video?strategy=confidence',
                files={'file': ('test.mp4', f, 'video/mp4')},
                timeout=120,
            )
        print(response.json())

except Exception as e:
    print(f"\n[API Test] Skipped: {e}")
    print("  Start the server with: uvicorn api.main:app --port 8000")
