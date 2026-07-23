import os
import torch
from functools import lru_cache
from src.models.ensemble import DeepfakeEnsemble
from src.models.predictor import DeepfakePredictor


@lru_cache(maxsize=1)
def get_predictor():
    """
    Loads both models once at server startup and keeps them in memory.

    Priority order for each model:
      1. PyTorch fine-tuned checkpoint  (.pt)
      2. PyTorch Phase-1 checkpoint     (.pt)
      3. Keras checkpoint               (.keras)  ← legacy / fallback
    """
    # ── Image model ────────────────────────────────────────────────────────
    IMG_PT_FT = 'checkpoints/image/finetune/best_model.pt'
    IMG_PT_P1 = 'checkpoints/image/best_model.pt'
    IMG_KR    = 'checkpoints/best_model.keras'

    if os.path.exists(IMG_PT_FT) or os.path.exists(IMG_PT_P1):
        from src.models.image_model_torch import PyTorchImageWrapper
        pt_path     = IMG_PT_FT if os.path.exists(IMG_PT_FT) else IMG_PT_P1
        image_model = PyTorchImageWrapper.load(pt_path, device='cpu')
        print(f"[API] Image model: PyTorch  →  {pt_path}")
    elif os.path.exists(IMG_KR):
        import tensorflow as tf
        image_model = tf.keras.models.load_model(IMG_KR)
        print(f"[API] Image model: Keras  →  {IMG_KR}")
    else:
        raise FileNotFoundError(
            "No image model checkpoint found. "
            "Expected one of: checkpoints/image/best_model.pt, "
            "checkpoints/best_model.keras"
        )

    # ── Video model ─────────────────────────────────────────────────────────
    VID_PT_FT = 'checkpoints/video/finetune/best_model.pt'
    VID_PT_P1 = 'checkpoints/video/best_model.pt'
    VID_KR    = 'checkpoints/video/best_model.keras'

    if os.path.exists(VID_PT_FT) or os.path.exists(VID_PT_P1):
        from src.models.video_model_torch import PyTorchVideoWrapper
        pt_path     = VID_PT_FT if os.path.exists(VID_PT_FT) else VID_PT_P1
        video_model = PyTorchVideoWrapper.load(pt_path, sequence_length=20, device='cpu')
        print(f"[API] Video model: PyTorch  →  {pt_path}")
    elif os.path.exists(VID_KR):
        import tensorflow as tf
        from src.models.video_model import VIDEO_MODEL_CUSTOM_OBJECTS
        video_model = tf.keras.models.load_model(
            VID_KR, custom_objects=VIDEO_MODEL_CUSTOM_OBJECTS
        )
        print(f"[API] Video model: Keras  →  {VID_KR}")
    else:
        video_model = None
        print("[API] WARNING: No video model checkpoint found.")

    ensemble = DeepfakeEnsemble(
        image_model     = image_model,
        video_model     = video_model,
        sequence_length = 20,
        strategy        = 'confidence',
    )
    return DeepfakePredictor(ensemble)


def predictor_dependency():
    """FastAPI dependency — injected into route functions."""
    return get_predictor()