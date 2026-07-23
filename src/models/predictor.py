import numpy as np
import cv2
import torch
from src.models.ensemble import DeepfakeEnsemble


class DeepfakePredictor:
    def __init__(self, ensemble: DeepfakeEnsemble):
        self.ensemble = ensemble
        self._gradcam = self._build_gradcam()

    def _build_gradcam(self):
        """Build the right GradCAM based on the image model type."""
        img_model = self.ensemble.image_model

        # PyTorch image model
        if hasattr(img_model, 'model') and hasattr(img_model.model, 'backbone'):
            from src.models.image_model_torch import GradCAMTorch
            return GradCAMTorch(img_model.model, device=str(img_model.device))

        # Keras image model (legacy fallback)
        try:
            from src.evaluation.gradcam import GradCAM
            return GradCAM(img_model)
        except Exception:
            return None

    # ── Public predict methods ─────────────────────────────────────────────

    def predict(self, source, generate_gradcam=True):
        """
        Universal predict method.
        source: file path (str) or numpy array (224,224,3) for images.
        """
        if isinstance(source, np.ndarray):
            return self._predict_image_array(source, generate_gradcam)
        elif isinstance(source, str):
            if source.lower().endswith(('.mp4', '.avi', '.mov')):
                return self._predict_video_file(source)
            else:
                return self._predict_image_file(source, generate_gradcam)
        else:
            raise ValueError("source must be a file path or numpy array")

    # ── Image predictions ──────────────────────────────────────────────────

    def _predict_image_file(self, img_path, generate_gradcam):
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(
                f"Could not read image at '{img_path}'. "
                "Check that the file exists and is a valid image."
            )
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Face detection (must match training pipeline in dataset_loader_torch.py)
        face_crop = self.ensemble.detector.detect_and_crop(img_rgb, target_size=(224, 224))
        if face_crop is None:
            h, w = img_rgb.shape[:2]
            s    = min(h, w)
            y1, x1 = (h - s) // 2, (w - s) // 2
            face_crop = cv2.resize(img_rgb[y1:y1+s, x1:x1+s], (224, 224))

        img_normalized = face_crop.astype(np.float32) / 255.0
        result = self.ensemble.predict_image(img_normalized)

        if generate_gradcam and self._gradcam is not None:
            result['gradcam']       = self._get_heatmap(img_normalized)
            result['original_image'] = face_crop

        result['input_type'] = 'image'
        return result

    def _predict_image_array(self, img_array, generate_gradcam):
        """img_array: (224,224,3) normalized float32."""
        result = self.ensemble.predict_image(img_array)

        if generate_gradcam and self._gradcam is not None:
            result['gradcam']       = self._get_heatmap(img_array)
            result['original_image'] = (img_array * 255).astype(np.uint8)

        result['input_type'] = 'image'
        return result

    # ── Video prediction ───────────────────────────────────────────────────

    def _predict_video_file(self, video_path):
        result = self.ensemble.predict_video(video_path)
        result['input_type'] = 'video'
        return result

    # ── GradCAM helper ─────────────────────────────────────────────────────

    def _get_heatmap(self, img_normalized: np.ndarray) -> np.ndarray:
        """Returns (224,224) heatmap array for either PyTorch or Keras GradCAM."""
        try:
            from src.models.image_model_torch import GradCAMTorch
            if isinstance(self._gradcam, GradCAMTorch):
                # Convert HWC → CHW tensor
                img_tensor = torch.tensor(
                    img_normalized.transpose(2, 0, 1)[np.newaxis],
                    dtype=torch.float32
                )
                return self._gradcam.get_heatmap(img_tensor)
        except ImportError:
            pass

        # Keras GradCAM
        img_batch = np.expand_dims(img_normalized, axis=0)
        return self._gradcam.get_heatmap_array(img_batch)

    # ── Display formatting ─────────────────────────────────────────────────

    def format_for_display(self, result):
        print("\n" + "=" * 40)
        print(f"  INPUT TYPE : {result['input_type'].upper()}")
        print(f"  VERDICT    : {result['label']}")
        print(f"  CONFIDENCE : {result['confidence']}%")
        print(f"  RAW SCORE  : {result['final_score']:.4f}")
        if 'image_model_score' in result:
            print(f"  IMAGE MODEL: {result['image_model_score']:.4f}")
            print(f"  VIDEO MODEL: {result['video_model_score']:.4f}")
            print(f"  STRATEGY   : {result['strategy_used']}")
            print(f"  FRAMES     : {result['frames_analyzed']}")
        print("=" * 40)