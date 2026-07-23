import numpy as np
import tensorflow as tf
from src.preprocessing.frame_extractor import FrameExtractor
from src.preprocessing.face_detector import FaceDetector


class DeepfakeEnsemble:
    def __init__(
        self,
        image_model,
        video_model,
        sequence_length=20,
        frame_interval=10,
        strategy='confidence'   
    ):
        
        self.image_model = image_model
        self.video_model = video_model
        self.sequence_length = sequence_length
        self.strategy = strategy

        self.extractor = FrameExtractor(
            frame_interval=frame_interval,
            max_frames=sequence_length * 2
        )
        self.detector = FaceDetector()


    def predict_image(self, img_array):
        """
        img_array: (224, 224, 3) normalized numpy array
        returns dict with score and label
        """
        img_batch = np.expand_dims(img_array, axis=0)  
        score = self.image_model.predict(img_batch, verbose=0)[0][0]

        return self._format_result(
            score=score,
            source='image_model'
        )

    def predict_video(self, video_path):
        
        
        frames = self.extractor.extract(video_path)

        
        faces = self.detector.process_frames(frames)

        # ── Face detection with centre-crop fallback ───────────────────────
        # Matches the training pipeline in video_dataset_torch.py:
        # if MediaPipe finds < 1 face, use centre-square crops so the model
        # still gets valid input instead of throwing an error.
        if len(faces) < 1:
            import cv2 as _cv2
            faces = []
            for frame in frames[:self.sequence_length * 2]:
                h, w = frame.shape[:2]
                s    = min(h, w)
                y1, x1 = (h - s) // 2, (w - s) // 2
                faces.append(_cv2.resize(frame[y1:y1+s, x1:x1+s], (224, 224)))

        if len(faces) < 1:
            raise ValueError(
                "Could not extract any frames from the video. "
                "The file may be corrupt or empty."
            )

        
        image_scores = self._score_frames(faces)

        
        sequence = self._build_sequence(faces)
        video_score = self.video_model.predict(
            np.expand_dims(sequence, axis=0), verbose=0
        )[0][0]

        
        final_score = self._combine(
            image_score=float(np.mean(image_scores)),
            video_score=float(video_score)
        )

        return {
            'final_score': final_score,
            'label': 'FAKE' if final_score > 0.5 else 'REAL',
            'confidence': self._to_confidence(final_score),
            'image_model_score': float(np.mean(image_scores)),
            'video_model_score': float(video_score),
            'per_frame_scores': image_scores,  # for timeline visualization
            'frames_analyzed': len(faces),
            'strategy_used': self.strategy
        }


    def _combine(self, image_score, video_score):
       
        if self.strategy == 'average':
            return self._average(image_score, video_score)

        elif self.strategy == 'weighted':
            return self._weighted(image_score, video_score)

        elif self.strategy == 'confidence':
            return self._confidence_based(image_score, video_score)

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _average(self, image_score, video_score):
        """
        Simple 50/50 average
        Use when both models are equally good
        """
        return (image_score + video_score) / 2

    def _weighted(self, image_score, video_score, image_weight=0.4, video_weight=0.6):
        """
        Video model gets more weight because temporal
        patterns are harder to fake than single frame artifacts
        """
        return (image_weight * image_score) + (video_weight * video_score)

    def _confidence_based(self, image_score, video_score):
        """
        Trust whichever model is more confident

        Confidence = how far the score is from 0.5
        Score of 0.9 → confidence 0.4 (very confident it's fake)
        Score of 0.6 → confidence 0.1 (barely above threshold)
        Score of 0.1 → confidence 0.4 (very confident it's real)

        The more confident model gets more weight
        """
        image_confidence = abs(image_score - 0.5)
        video_confidence = abs(video_score - 0.5)

        total = image_confidence + video_confidence

        if total == 0:
            return 0.5

        image_weight = image_confidence / total
        video_weight = video_confidence / total

        return (image_weight * image_score) + (video_weight * video_score)

    

    def _score_frames(self, faces):
        """
        Run image model on each face individually
        Returns list of per-frame scores
        Returns list of per-frame scores used for the timeline visualization in the frontend
        """
        scores = []
        for face in faces:
            normalized = face.astype(np.float32) / 255.0
            batch = np.expand_dims(normalized, axis=0)
            score = self.image_model.predict(batch, verbose=0)[0][0]
            scores.append(float(score))
        return scores

    def _build_sequence(self, faces):
        """
        Builds fixed-length sequence for video model
        Same logic as VideoDataset._get_fixed_sequence()
        """
        n = len(faces)
        target = self.sequence_length

        if n >= target:
            indices = np.linspace(0, n-1, target, dtype=int)
            sequence = np.array([faces[i] for i in indices])
        else:
            sequence = list(faces)
            while len(sequence) < target:
                sequence.append(faces[-1])
            sequence = np.array(sequence)

        return sequence.astype(np.float32) / 255.0

    def _to_confidence(self, score):
        """
        Converts raw score to human readable confidence
        score=0.9  → "90% confident it's FAKE"
        score=0.2  → "80% confident it's REAL"
        score=0.5  → "50% — uncertain"
        """
        if score > 0.5:
            return round((score - 0.5) * 2 * 100, 1)  # scale 0.5-1.0 to 0-100%
        else:
            return round((0.5 - score) * 2 * 100, 1)  # scale 0.0-0.5 to 100-0%

    def _format_result(self, score, source):
        return {
            'final_score': float(score),
            'label': 'FAKE' if score > 0.5 else 'REAL',
            'confidence': self._to_confidence(score),
            'source': source
        }

    

    @classmethod
    def load(cls, image_model_path, video_model_path, **kwargs):
        """
        Convenience method to load both models from disk
        Usage:
            ensemble = DeepfakeEnsemble.load(
                image_model_path='checkpoints/best_model.keras',
                video_model_path='checkpoints/video/best_model.keras'
            )
        """
        from src.models.video_model import VIDEO_MODEL_CUSTOM_OBJECTS

        image_model = tf.keras.models.load_model(image_model_path)

        video_model = tf.keras.models.load_model(
            video_model_path,
            custom_objects=VIDEO_MODEL_CUSTOM_OBJECTS
        )

        print("Both models loaded successfully")
        return cls(image_model=image_model, video_model=video_model, **kwargs)